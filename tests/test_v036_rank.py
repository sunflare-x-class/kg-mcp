"""v0.3.6-a: kg_rank parity with engine degree queries, scope, cycle edges, ties."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.models import GraphValidationError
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


def _seed_graph(tmp_path: Path) -> tuple[Any, Any]:
    mcp, ctx = create_server(db_path=tmp_path / "rank.json", workspace_root=tmp_path)
    g = ctx.graph
    for fid in (
        "pkg/a.py",
        "pkg/b.py",
        "pkg/c.py",
        "pkg/d.py",
        "tests/t1.py",
        "tests/t2.py",
    ):
        g.add_node(fid, "file", f"File {fid}")
    for cid in (
        "pkg/a.py:Base1",
        "pkg/a.py:Base2",
        "pkg/b.py:Child1",
        "pkg/b.py:Child2",
        "pkg/c.py:Multi",
        "tests/t1.py:TestSub",
    ):
        g.add_node(cid, "class", f"Class {cid}")

    # File imports:
    # pkg/a.py imported by pkg/b.py, pkg/c.py, tests/t1.py, tests/t2.py (2 in pkg/, 4 total)
    # pkg/b.py imported by pkg/c.py, pkg/d.py (2 in pkg/, tie with pkg/a.py in pkg/!)
    # pkg/c.py <-> pkg/d.py cycle via cycle_fallback
    g.add_edge("pkg/b.py", "pkg/a.py", "depends_on")
    g.add_edge("pkg/c.py", "pkg/a.py", "depends_on")
    g.add_edge("tests/t1.py", "pkg/a.py", "depends_on")
    g.add_edge("tests/t2.py", "pkg/a.py", "depends_on")
    g.add_edge("pkg/c.py", "pkg/b.py", "depends_on")
    g.add_edge("pkg/d.py", "pkg/b.py", "depends_on")
    g.add_edge("pkg/d.py", "pkg/c.py", "depends_on")
    g.add_edge(
        "pkg/c.py",
        "pkg/d.py",
        "related_to",
        metadata={"reason": "cycle_fallback", "original_relation": "depends_on"},
    )

    # Class inheritance:
    # pkg/c.py:Multi has 2 direct bases (Base1, Base2)
    # pkg/b.py:Child1 has 1 direct base (Base1)
    # pkg/b.py:Child2 has 1 direct base (Base1)
    # tests/t1.py:TestSub has 1 direct base (Base1)
    g.add_edge("pkg/c.py:Multi", "pkg/a.py:Base1", "inherits_from")
    g.add_edge("pkg/c.py:Multi", "pkg/a.py:Base2", "inherits_from")
    g.add_edge("pkg/b.py:Child1", "pkg/a.py:Base1", "inherits_from")
    g.add_edge("pkg/b.py:Child2", "pkg/a.py:Base1", "inherits_from")
    g.add_edge("tests/t1.py:TestSub", "pkg/a.py:Base1", "inherits_from")
    return mcp, ctx


@pytest.mark.parametrize(
    ("by", "node_type", "relation", "sort_by", "within", "at_least"),
    [
        ("importers", "file", "depends_on", "in_degree", None, None),
        ("importers", "file", "depends_on", "in_degree", "pkg/", 2),
        ("imports", "file", "depends_on", "out_degree", "pkg/", None),
        ("subclasses", "class", "inherits_from", "in_degree", None, 1),
        ("subclasses", "class", "inherits_from", "in_degree", "pkg/", None),
        ("bases", "class", "inherits_from", "out_degree", None, 2),
        ("bases", "class", "inherits_from", "out_degree", "pkg/", 1),
    ],
)
def test_kg_rank_matches_engine_degree_query(
    tmp_path: Path,
    by: str,
    node_type: str,
    relation: str,
    sort_by: str,
    within: str | None,
    at_least: int | None,
) -> None:
    mcp, ctx = _seed_graph(tmp_path)
    ranked = _call(
        mcp,
        "kg_rank",
        {"by": by, "within": within, "at_least": at_least, "top": 20},
    )
    assert ranked["ok"] is True
    expected = ctx.graph.search_nodes(
        node_type=node_type,
        relations=[relation],
        within=within,
        sort_by=sort_by,  # type: ignore[arg-type]
        min_degree=at_least,
        limit=20,
    )
    deg_key = "in_degree" if sort_by == "in_degree" else "out_degree"
    assert ranked["total_qualifying"] == expected["total_matches"]
    assert ranked["count"] == expected["count"]
    assert ranked["results"] == [
        {"id": m["id"], "n": m[deg_key]} for m in expected["matches"]
    ]
    assert ranked["complete"] is True


def test_kg_rank_cycle_edges_scope_and_deterministic_ties(tmp_path: Path) -> None:
    mcp, _ctx = _seed_graph(tmp_path)
    # In pkg/, pkg/a.py has 2 importers (b, c), pkg/b.py has 2 (c, d),
    # pkg/c.py has 1 (d), pkg/d.py has 1 (cycle_fallback from c).
    scoped = _call(mcp, "kg_rank", {"by": "importers", "within": "pkg/", "top": 10})
    assert scoped["results"] == [
        {"id": "pkg/a.py", "n": 2},
        {"id": "pkg/b.py", "n": 2},
        {"id": "pkg/c.py", "n": 1},
        {"id": "pkg/d.py", "n": 1},
    ]
    assert scoped["answer"] == "files by direct importers in pkg/ (both endpoints)"

    # Cycle fallback counted in direct imports for pkg/c.py (imports a, b, and cycle-fallback d -> 3)
    imports = _call(mcp, "kg_rank", {"by": "imports", "within": "pkg/", "at_least": 2})
    assert imports["results"] == [
        {"id": "pkg/c.py", "n": 3},
        {"id": "pkg/d.py", "n": 2},
    ]


def test_kg_rank_top_truncation_and_validation(tmp_path: Path) -> None:
    mcp, ctx = _seed_graph(tmp_path)
    top1 = _call(mcp, "kg_rank", {"by": "bases", "at_least": 1, "top": 1})
    assert top1["count"] == 1
    assert top1["total_qualifying"] == 4
    assert top1["complete"] is False and top1["has_more"] is True  # at_least=N is a set question
    assert top1["results"] == [{"id": "pkg/c.py:Multi", "n": 2}]

    top_k = _call(mcp, "kg_rank", {"by": "bases", "top": 1})  # top-K is complete as asked
    assert top_k["complete"] is True and top_k["has_more"] is True

    # Forgiving coercion works
    coerced = _call(mcp, "kg_rank", {"by": "BASES", "at_least": "2", "top": "5"})
    assert coerced["results"] == [{"id": "pkg/c.py:Multi", "n": 2}]
    assert "input_corrections" in coerced

    with pytest.raises(GraphValidationError):
        ctx.graph.rank_nodes(by="unknown")
    with pytest.raises(GraphValidationError):
        ctx.graph.rank_nodes(by="bases", at_least=-1)
    with pytest.raises(GraphValidationError):
        ctx.graph.rank_nodes(by="bases", top=0)
