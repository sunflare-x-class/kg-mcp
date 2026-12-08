"""Unit and MCP integration tests for kg-mcp v0.3.2 (Phases A, B, and C)."""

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

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import GraphValidationError, NodeNotFoundError, RelationNotFoundError
from kg_mcp.registry import LayerRegistry
from kg_mcp.server import create_server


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


def _call(mcp: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    async def _run() -> Any:
        return _payload(await mcp.call_tool(name, arguments or {}))

    return asyncio.run(_run())


def _fb_meta(original_relation: str = "depends_on") -> dict[str, Any]:
    return {
        "managed_by": "ast_sync",
        "reason": "cycle_fallback",
        "original_relation": original_relation,
    }


def _seed_cycle_graph(graph: LayeredKnowledgeGraph) -> None:
    """Create a 2-node cycle (A<->B), 3-node cycle (X->Y->Z->X), and an unrelated manual link."""
    for nid in ("A", "B", "C", "X", "Y", "Z", "M1", "M2", "C1", "C2"):
        graph.add_node(nid, "file")

    # 2-node cycle: A -> B (depends_on), B -> A (cycle_fallback); C -> A (depends_on)
    graph.add_edge("A", "B", "depends_on", metadata={"managed_by": "ast_sync"})
    graph.add_edge("B", "A", "related_to", metadata=_fb_meta("depends_on"))
    graph.add_edge("C", "A", "depends_on", metadata={"managed_by": "ast_sync"})

    # 3-node transitive cycle: X -> Y -> Z (depends_on), Z -> X (cycle_fallback)
    graph.add_edge("X", "Y", "depends_on", metadata={"managed_by": "ast_sync"})
    graph.add_edge("Y", "Z", "depends_on", metadata={"managed_by": "ast_sync"})
    graph.add_edge("Z", "X", "related_to", metadata=_fb_meta("depends_on"))

    # Manual non-fallback related_to edges + different original_relation fallback
    graph.add_edge("M1", "M2", "related_to", metadata={"note": "manual"})
    graph.add_edge("M2", "M1", "related_to", metadata={"reason": "semantic_link"})
    graph.add_edge("C1", "C2", "calls", metadata={"managed_by": "ast_sync"})
    graph.add_edge("C2", "C1", "related_to", metadata=_fb_meta("calls"))


# ---------------------------------------------------------------------------
# Phase A: Cycle-Fallback Visibility
# ---------------------------------------------------------------------------


def test_topological_sort_clean_dag_matches_v031_keys(tmp_path: Path) -> None:
    mcp, ctx = create_server(db_path=tmp_path / "clean.json", workspace_root=tmp_path)
    ctx.graph.add_node("a.py", "file")
    ctx.graph.add_node("b.py", "file")
    ctx.graph.add_edge("a.py", "b.py", "depends_on")
    ctx.graph.add_edge("b.py", "a.py", "related_to", metadata={"note": "manual link"})

    res = _call(mcp, "kg_topological_sort", {"relation": "depends_on"})
    assert set(res) == {"ok", "relation", "topological_direction", "order", "count"}
    assert res["order"] == ["b.py", "a.py"]
    assert res["count"] == 2


def test_cycle_fallback_visibility_two_and_three_node_and_self_loop(tmp_path: Path) -> None:
    mcp, ctx = create_server(db_path=tmp_path / "cycles.json", workspace_root=tmp_path)
    _seed_cycle_graph(ctx.graph)

    full = _call(mcp, "kg_topological_sort", {"relation": "depends_on"})
    assert full["ok"] is True
    assert full["recorded_cycles_detected"] is True
    assert full["cycle_groups"] == [["A", "B"], ["X", "Y", "Z"]]
    assert full["cycle_fallback_edges"] == [
        {"source": "B", "target": "A", "original_relation": "depends_on"},
        {"source": "Z", "target": "X", "original_relation": "depends_on"},
    ]

    # Subset containing both endpoints of 2-node cycle + extra node C
    sub_ab = _call(
        mcp,
        "kg_topological_sort",
        {"relation": "depends_on", "subset_nodes": ["A", "B", "C"]},
    )
    assert sub_ab["recorded_cycles_detected"] is True
    assert sub_ab["cycle_groups"] == [["A", "B"]]
    assert sub_ab["cycle_fallback_edges"] == [
        {"source": "B", "target": "A", "original_relation": "depends_on"}
    ]

    # Subset containing only one node of 2-node cycle -> no cycle inside subset
    sub_ac = _call(
        mcp,
        "kg_topological_sort",
        {"relation": "depends_on", "subset_nodes": ["A", "C"]},
    )
    assert "recorded_cycles_detected" not in sub_ac
    assert "cycle_fallback_edges" not in sub_ac
    assert "cycle_groups" not in sub_ac

    # 3-node transitive cycle detected even when intermediate Y is omitted
    sub_xz = _call(
        mcp,
        "kg_topological_sort",
        {"relation": "depends_on", "subset_nodes": ["X", "Z"]},
    )
    assert sub_xz["recorded_cycles_detected"] is True
    assert sub_xz["cycle_groups"] == [["X", "Y", "Z"]]
    assert sub_xz["cycle_fallback_edges"] == [
        {"source": "Z", "target": "X", "original_relation": "depends_on"}
    ]

    # Self-loop fallback
    ctx.graph.add_node("S", "file")
    ctx.graph.add_edge("S", "S", "related_to", metadata=_fb_meta("depends_on"))
    sub_s = _call(
        mcp,
        "kg_topological_sort",
        {"relation": "depends_on", "subset_nodes": ["S", "C"]},
    )
    assert sub_s["recorded_cycles_detected"] is True
    assert sub_s["cycle_groups"] == [["S"]]
    assert sub_s["cycle_fallback_edges"] == [
        {"source": "S", "target": "S", "original_relation": "depends_on"}
    ]

    # Manual non-fallback related_to edges are never flagged
    graph_manual = LayeredKnowledgeGraph()
    graph_manual.add_node("P", "file")
    graph_manual.add_node("Q", "file")
    graph_manual.add_edge("P", "Q", "depends_on")
    graph_manual.add_edge("Q", "P", "related_to", metadata={"reason": "not_a_cycle_fallback"})
    assert graph_manual.get_cycle_fallback_analysis("depends_on") == {
        "cycle_fallback_edges": [],
        "cycle_groups": [],
    }


def test_cycle_fallback_deep_chain_no_recursion_error_and_validation() -> None:
    graph = LayeredKnowledgeGraph()
    depth = 1500
    nodes = [{"node_id": f"n_{i:04d}.py", "node_type": "file"} for i in range(depth)]
    edges = [
        {"source": f"n_{i:04d}.py", "target": f"n_{i + 1:04d}.py", "relation": "depends_on"}
        for i in range(depth - 1)
    ]
    edges.append(
        {
            "source": f"n_{depth - 1:04d}.py",
            "target": "n_0000.py",
            "relation": "related_to",
            "metadata": _fb_meta("depends_on"),
        }
    )
    graph.upsert_batch(nodes=nodes, edges=edges)

    analysis = graph.get_cycle_fallback_analysis("depends_on")
    assert len(analysis["cycle_groups"]) == 1
    assert len(analysis["cycle_groups"][0]) == depth
    assert analysis["cycle_fallback_edges"] == [
        {"source": f"n_{depth - 1:04d}.py", "target": "n_0000.py", "original_relation": "depends_on"}
    ]
    assert graph.get_cycle_fallback_analysis("depends_on", subset_nodes=[]) == {
        "cycle_fallback_edges": [],
        "cycle_groups": [],
    }
    with pytest.raises(RelationNotFoundError):
        graph.get_cycle_fallback_analysis("missing_relation")
    with pytest.raises(NodeNotFoundError):
        graph.get_cycle_fallback_analysis("depends_on", subset_nodes=["does_not_exist.py"])

    # When associative pack (related_to) is disabled, fallback analysis is an O(1) no-op
    restricted = LayeredKnowledgeGraph(registry=LayerRegistry(["structural", "dependency"]))
    restricted.add_node("a.py", "file")
    restricted.add_node("b.py", "file")
    restricted.add_edge("a.py", "b.py", "depends_on")
    assert restricted.get_cycle_fallback_analysis("depends_on") == {
        "cycle_fallback_edges": [],
        "cycle_groups": [],
    }


def test_cycle_fallback_analysis_excludes_native_cycles_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = LayeredKnowledgeGraph()
    for nid in ("F1", "F2", "N1", "N2"):
        graph.add_node(nid, "file")

    # Fallback-induced cycle on cyclic relation 'notifies'
    graph.add_edge("F1", "F2", "notifies")
    graph.add_edge("F2", "F1", "related_to", metadata=_fb_meta("notifies"))

    # Native 2-cycle on 'notifies' without any cycle_fallback edge
    graph.add_edge("N1", "N2", "notifies")
    graph.add_edge("N2", "N1", "notifies")

    analysis = graph.get_cycle_fallback_analysis("notifies")
    assert analysis == {
        "cycle_fallback_edges": [
            {"source": "F2", "target": "F1", "original_relation": "notifies"}
        ],
        "cycle_groups": [["F1", "F2"]],
    }

    # Verify kg_topological_sort acquires ctx.graph.lock around both topological_sort and
    # get_cycle_fallback_analysis on a single consistent snapshot.
    mcp, ctx = create_server(db_path=tmp_path / "topo_lock.json", workspace_root=tmp_path)
    for nid in ("a.py", "b.py"):
        ctx.graph.add_node(nid, "file")
    ctx.graph.add_edge("a.py", "b.py", "depends_on")
    ctx.graph.add_edge("b.py", "a.py", "related_to", metadata=_fb_meta("depends_on"))

    lock_depth = 0

    class _SpyLock:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __enter__(self) -> Any:
            nonlocal lock_depth
            lock_depth += 1
            return self._inner.__enter__()

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            nonlocal lock_depth
            try:
                return self._inner.__exit__(exc_type, exc, tb)
            finally:
                lock_depth -= 1

    observed_depths: list[int] = []
    orig_topo = ctx.graph.topological_sort
    orig_cf = ctx.graph.get_cycle_fallback_analysis

    def spy_topo(*args: Any, **kwargs: Any) -> list[str]:
        observed_depths.append(lock_depth)
        return orig_topo(*args, **kwargs)

    def spy_cf(*args: Any, **kwargs: Any) -> dict[str, Any]:
        observed_depths.append(lock_depth)
        return orig_cf(*args, **kwargs)

    monkeypatch.setattr(ctx.graph, "_lock", _SpyLock(ctx.graph._lock))
    monkeypatch.setattr(ctx.graph, "topological_sort", spy_topo)
    monkeypatch.setattr(ctx.graph, "get_cycle_fallback_analysis", spy_cf)

    res = _call(mcp, "kg_topological_sort", {"relation": "depends_on"})
    assert res["ok"] is True
    assert res["order"] == ["b.py", "a.py"]
    assert res["recorded_cycles_detected"] is True
    assert res["cycle_groups"] == [["a.py", "b.py"]]
    # Outer @guarded_tool lock + explicit `with ctx.graph.lock:` inside kg_topological_sort => depth >= 2
    assert observed_depths == [2, 2]
    assert lock_depth == 0


def test_graph_stats_and_find_path_cycle_fallback_visibility(tmp_path: Path) -> None:
    mcp, ctx = create_server(db_path=tmp_path / "stats_path.json", workspace_root=tmp_path)
    ctx.graph.add_node("a.py", "file")
    ctx.graph.add_node("b.py", "file")
    ctx.graph.add_edge("a.py", "b.py", "depends_on")

    clean_stats = _call(mcp, "kg_graph_stats")
    assert "cycle_fallback_edges_by_relation" not in clean_stats

    clean_fp = _call(
        mcp,
        "kg_find_path",
        {"source": "b.py", "target": "a.py", "relations": ["depends_on"]},
    )
    assert clean_fp["found"] is False
    assert "cycle_fallback_edges_in_scope" not in clean_fp
    assert "cycle_fallback" not in clean_fp["diagnostic"]

    # Add cycle fallbacks across two relations
    _seed_cycle_graph(ctx.graph)
    stats = _call(mcp, "kg_graph_stats")
    assert stats["cycle_fallback_edges_by_relation"] == {"calls": 1, "depends_on": 2}

    # v0.3.3: the v0.3.2 retry diagnostic is kept for include_cycle_fallback=False ...
    fp_cycle = _call(
        mcp,
        "kg_find_path",
        {
            "source": "B",
            "target": "A",
            "relations": ["depends_on"],
            "include_cycle_fallback": False,
        },
    )
    assert fp_cycle["found"] is False
    assert fp_cycle["cycle_fallback_edges_in_scope"] == 1
    assert "cycle_fallback" in fp_cycle["diagnostic"]
    assert "related_to" in fp_cycle["diagnostic"]

    # ... while the default (include_cycle_fallback=True) follows the fallback edge directly.
    fp_default = _call(
        mcp,
        "kg_find_path",
        {"source": "B", "target": "A", "relations": ["depends_on"]},
    )
    assert fp_default["found"] is True
    assert fp_default["cycle_fallback_edges_used"] == 1
    assert fp_default["paths"][0]["edges"] == [
        {"source": "B", "relation": "depends_on", "target": "A", "cycle_fallback": True}
    ]

    # Including related_to resolves the path and suppresses fallback hint on miss
    fp_with_rel = _call(
        mcp,
        "kg_find_path",
        {"source": "B", "target": "A", "relations": ["depends_on", "related_to"]},
    )
    assert fp_with_rel["found"] is True
    assert fp_with_rel["shortest_hops"] == 1

    fp_miss_with_rel = _call(
        mcp,
        "kg_find_path",
        {"source": "A", "target": "M1", "relations": ["depends_on", "related_to"]},
    )
    assert fp_miss_with_rel["found"] is False
    assert "cycle_fallback_edges_in_scope" not in fp_miss_with_rel


def test_topological_sort_budget_trims_order_before_cycle_diagnostics(tmp_path: Path) -> None:
    mcp, ctx = create_server(
        db_path=tmp_path / "budget.json",
        workspace_root=tmp_path,
        max_response_chars=4000,
    )
    nodes = [{"node_id": f"mod_{i:04d}.py", "node_type": "file"} for i in range(400)]
    edges = [
        {"source": f"mod_{i:04d}.py", "target": f"mod_{i + 1:04d}.py", "relation": "depends_on"}
        for i in range(399)
    ]
    edges.append(
        {
            "source": "mod_0001.py",
            "target": "mod_0000.py",
            "relation": "related_to",
            "metadata": _fb_meta("depends_on"),
        }
    )
    ctx.graph.upsert_batch(nodes=nodes, edges=edges)

    res = _call(mcp, "kg_topological_sort", {"relation": "depends_on"})
    assert res["ok"] is True
    assert res["truncated"] is True
    assert res["truncation"]["omitted"]["order"] > 0
    assert "cycle_fallback_edges" not in res["truncation"]["omitted"]
    assert res["recorded_cycles_detected"] is True
    assert res["cycle_fallback_edges"] == [
        {"source": "mod_0001.py", "target": "mod_0000.py", "original_relation": "depends_on"}
    ]
    assert res["cycle_groups"] == [["mod_0000.py", "mod_0001.py"]]


# ---------------------------------------------------------------------------
# Phase B: Scoped Directional kg_search_nodes
# ---------------------------------------------------------------------------


def _build_hub_graph() -> LayeredKnowledgeGraph:
    graph = LayeredKnowledgeGraph()
    nodes = [
        ("pkg", "module", "Root package"),
        ("pkg/sub", "module", "Subpackage"),
        ("pkg/core.py", "file", "Core implementation " + "x" * 160 + " SECRET_NEEDLE"),
        ("pkg/sub/exec.py", "file", "Executor"),
        ("pkg/sub/helper.py", "file", "Helper"),
        ("pkg/cli.py", "file", "CLI entrypoint"),
        ("pkg_other/a.py", "file", "Sibling package file"),
        ("tests/test_core.py", "file", "Tests for core"),
        ("tests/test_exec.py", "file", "Tests for exec"),
        ("pkg/core.py:Core", "class", "Core class"),
        ("pkg/cli.py:Cli", "class", "Cli class"),
    ]
    for nid, ntype, desc in nodes:
        graph.add_node(nid, ntype, description=desc)

    # Structural part_of / inheritance noise
    graph.add_edge("pkg/core.py", "pkg", "part_of")
    graph.add_edge("pkg/cli.py", "pkg", "part_of")
    graph.add_edge("pkg/sub/exec.py", "pkg/sub", "part_of")
    graph.add_edge("pkg/core.py:Core", "pkg/core.py", "part_of")
    graph.add_edge("pkg/cli.py:Cli", "pkg/cli.py", "part_of")
    graph.add_edge("pkg/cli.py:Cli", "pkg/core.py:Core", "inherits_from")

    # depends_on inside pkg/:
    # pkg/core.py in=1 (cli), out=0
    # pkg/sub/exec.py in=2 (cli, helper), out=0
    # pkg/cli.py in=0, out=3 (core, sub/exec, pkg_other/a)
    graph.add_edge("pkg/cli.py", "pkg/core.py", "depends_on")
    graph.add_edge("pkg/cli.py", "pkg/sub/exec.py", "depends_on")
    graph.add_edge("pkg/sub/helper.py", "pkg/sub/exec.py", "depends_on")
    graph.add_edge("pkg/cli.py", "pkg_other/a.py", "depends_on")

    # External tests/ edges inflating pkg/core.py total & in-degree if unscoped
    graph.add_edge("tests/test_core.py", "pkg/core.py", "depends_on")
    graph.add_edge("tests/test_exec.py", "pkg/core.py", "depends_on")
    graph.add_edge("tests/test_core.py", "pkg/cli.py", "calls")
    return graph


def test_search_nodes_default_keys_and_directional_hubs() -> None:
    graph = _build_hub_graph()

    # Default invocation preserves exact v0.3.1 keys
    default_res = graph.search_nodes(node_type="file", limit=3)
    assert set(default_res) == {"matches", "count", "total_matches"}
    for item in default_res["matches"]:
        assert set(item) == {"id", "type", "total_degree", "description", "parent_id"}
        assert "in_degree" not in item
        assert "out_degree" not in item

    # T4 pattern: internal depends_on in_degree hubs inside pkg/ excluding tests/ and pkg_other/
    t4_in = graph.search_nodes(
        node_type="file",
        id_prefix="pkg/",
        neighbor_prefix="pkg/",
        relations=["depends_on", "depends_on"],
        sort_by="in_degree",
        include_description=False,
        limit=5,
    )
    assert t4_in["degree_scope"] == {
        "relations": ["depends_on"],
        "id_prefix": "pkg/",
        "neighbor_prefix": "pkg/",
        "sort_by": "in_degree",
    }
    assert [(m["id"], m["in_degree"], m["out_degree"], m["total_degree"]) for m in t4_in["matches"]] == [
        ("pkg/sub/exec.py", 2, 0, 2),
        ("pkg/core.py", 1, 0, 1),
        ("pkg/cli.py", 0, 2, 2),
        ("pkg/sub/helper.py", 0, 1, 1),
    ]
    assert all("description" not in m for m in t4_in["matches"])
    # Trailing slash prevented matching pkg_other/a.py
    assert all(m["id"].startswith("pkg/") for m in t4_in["matches"])

    # T4 out_degree inside pkg/ (pkg/cli.py has 2 pkg/ targets + 1 pkg_other/ target)
    t4_out = graph.search_nodes(
        node_type="file",
        id_prefix="./pkg/",
        neighbor_prefix=".\\pkg\\",
        relations=["depends_on"],
        sort_by="out_degree",
        include_description=False,
        limit=5,
    )
    assert t4_out["matches"][0]["id"] == "pkg/cli.py"
    assert t4_out["matches"][0]["out_degree"] == 2

    # MT1 pattern: subpackage files imported by pkg/
    mt1 = graph.search_nodes(
        node_type="file",
        id_prefix="pkg/sub/",
        neighbor_prefix="pkg/",
        relations=["depends_on"],
        sort_by="in_degree",
        include_description=False,
    )
    assert [(m["id"], m["in_degree"]) for m in mt1["matches"]] == [
        ("pkg/sub/exec.py", 2),
        ("pkg/sub/helper.py", 0),
    ]

    # Deterministic lexicographic tie-breaking when degrees match
    tie_graph = LayeredKnowledgeGraph()
    for nid in ("z.py", "a.py", "m.py"):
        tie_graph.add_node(nid, "file")
    tie_graph.add_edge("m.py", "z.py", "depends_on")
    tie_graph.add_edge("m.py", "a.py", "depends_on")
    tied = tie_graph.search_nodes(relations=["depends_on"], sort_by="in_degree")
    assert [m["id"] for m in tied["matches"]] == ["a.py", "z.py", "m.py"]


def test_search_nodes_description_query_and_degree_bounds_and_validation() -> None:
    graph = _build_hub_graph()

    # Query still matches full untruncated description even with include_description=False
    hidden_desc = graph.search_nodes(query="SECRET_NEEDLE", include_description=False)
    assert [m["id"] for m in hidden_desc["matches"]] == ["pkg/core.py"]
    assert "description" not in hidden_desc["matches"][0]

    # min_degree / max_degree filter on active metric:
    # For pkg/cli.py under depends_on (unfiltered neighbors): in=0, out=3, total=3
    only_in = graph.search_nodes(
        node_type="file",
        id_prefix="pkg/",
        relations=["depends_on"],
        sort_by="in_degree",
        min_degree=2,
        max_degree=2,
    )
    assert [m["id"] for m in only_in["matches"]] == ["pkg/sub/exec.py"]

    only_out = graph.search_nodes(
        node_type="file",
        id_prefix="pkg/",
        relations=["depends_on"],
        sort_by="out_degree",
        min_degree=3,
    )
    assert [m["id"] for m in only_out["matches"]] == ["pkg/cli.py"]

    # Default sort_by="id" filters on total_degree
    total_deg = graph.search_nodes(
        node_type="file",
        id_prefix="pkg/",
        neighbor_prefix="pkg/",
        relations=["depends_on"],
        min_degree=2,
    )
    assert [m["id"] for m in total_deg["matches"]] == ["pkg/cli.py", "pkg/sub/exec.py"]

    # Validation checks
    with pytest.raises(RelationNotFoundError):
        graph.search_nodes(relations=["bogus"])
    with pytest.raises(GraphValidationError, match="relations cannot be empty"):
        graph.search_nodes(relations=[])
    with pytest.raises(GraphValidationError, match="sort_by"):
        graph.search_nodes(sort_by="pagerank")  # type: ignore[arg-type]
    with pytest.raises(GraphValidationError, match="control characters"):
        graph.search_nodes(id_prefix="pkg/\n")
    with pytest.raises(GraphValidationError, match="control characters"):
        graph.search_nodes(neighbor_prefix="pkg/\t")
    for bad_prefix in ("", "   ", "./", "././"):
        with pytest.raises(GraphValidationError, match="non-empty"):
            graph.search_nodes(id_prefix=bad_prefix)


# ---------------------------------------------------------------------------
# Phase C: Scoped Blast Radius
# ---------------------------------------------------------------------------


def test_analyze_blast_radius_scoped_relations_prefix_and_max_hops() -> None:
    graph = LayeredKnowledgeGraph()
    for nid in (
        "pkg/base.py",
        "pkg/mid.py",
        "pkg/top.py",
        "pkg/only_via_test.py",
        "pkg/caller.py",
        "pkg/subclass.py",
        "tests/test_base.py",
    ):
        graph.add_node(nid, "file")

    # depends_on chain: pkg/top -> pkg/mid -> pkg/base
    graph.add_edge("pkg/mid.py", "pkg/base.py", "depends_on")
    graph.add_edge("pkg/top.py", "pkg/mid.py", "depends_on")
    # Cross-edge at hop 1 and external test shortcut:
    # pkg/only_via_test -> tests/test_base -> pkg/base
    graph.add_edge("tests/test_base.py", "pkg/base.py", "depends_on")
    graph.add_edge("pkg/only_via_test.py", "tests/test_base.py", "depends_on")
    # Non-depends_on impact relations
    graph.add_edge("pkg/caller.py", "pkg/base.py", "calls")
    graph.add_edge("pkg/subclass.py", "pkg/base.py", "inherits_from")

    # Default invocation keeps exact v0.3.1 keys (no id_prefix, max_hops, max_hops_reached)
    default_blast = graph.analyze_blast_radius("pkg/base.py")
    assert set(default_blast) == {
        "target_node",
        "active_impact_relations",
        "total_affected",
        "direct_impacts",
        "transitive_impacts",
        "counts_by_relation",
        "affected_by_hop",
    }
    assert default_blast["total_affected"] == 6

    # relations=["depends_on"] excludes calls & inherits_from
    dep_only = graph.analyze_blast_radius("pkg/base.py", relations=["depends_on"])
    assert dep_only["active_impact_relations"] == ["depends_on"]
    assert dep_only["total_affected"] == 4
    assert "pkg/caller.py" not in dep_only["direct_impacts"]
    assert "pkg/subclass.py" not in dep_only["direct_impacts"]

    # id_prefix="pkg/" excludes tests/test_base.py AND blocks shortcut to pkg/only_via_test.py
    pkg_only = graph.analyze_blast_radius(
        "pkg/base.py",
        relations=["depends_on"],
        id_prefix="./pkg/",
    )
    assert pkg_only["id_prefix"] == "pkg/"
    assert pkg_only["direct_impacts"] == ["pkg/mid.py"]
    assert pkg_only["transitive_impacts"] == ["pkg/top.py"]
    assert pkg_only["total_affected"] == 2
    assert "max_hops" not in pkg_only
    assert "max_hops_reached" not in pkg_only

    # max_hops=1 stops before pkg/top.py and sets max_hops_reached=True
    hop1 = graph.analyze_blast_radius(
        "pkg/base.py",
        relations=["depends_on"],
        id_prefix="pkg/",
        max_hops=1,
    )
    assert hop1["max_hops"] == 1
    assert hop1["max_hops_reached"] is True
    assert hop1["direct_impacts"] == ["pkg/mid.py"]
    assert hop1["transitive_impacts"] == []
    assert hop1["total_affected"] == 1

    # max_hops=2 reaches pkg/top.py and exhausts pkg/ callers -> max_hops_reached=False
    hop2 = graph.analyze_blast_radius(
        "pkg/base.py",
        relations=["depends_on"],
        id_prefix="pkg/",
        max_hops=2,
    )
    assert hop2["max_hops"] == 2
    assert hop2["max_hops_reached"] is False
    assert hop2["total_affected"] == 2

    # max_hops=1 on pkg/mid.py has only pkg/top.py (no hop-2 callers) -> max_hops_reached=False
    hop1_mid = graph.analyze_blast_radius(
        "pkg/mid.py",
        relations=["depends_on"],
        id_prefix="pkg/",
        max_hops=1,
    )
    assert hop1_mid["direct_impacts"] == ["pkg/top.py"]
    assert hop1_mid["max_hops_reached"] is False

    # Target outside id_prefix still starts at hop 0 and finds pkg/ callers
    graph.add_node("ext/shared.py", "file")
    graph.add_edge("pkg/base.py", "ext/shared.py", "depends_on")
    ext_blast = graph.analyze_blast_radius(
        "ext/shared.py",
        relations=["depends_on"],
        id_prefix="pkg/",
        max_hops=1,
    )
    assert ext_blast["direct_impacts"] == ["pkg/base.py"]
    assert ext_blast["max_hops_reached"] is True

    # Validation checks
    with pytest.raises(GraphValidationError, match="relations cannot be empty"):
        graph.analyze_blast_radius("pkg/base.py", relations=[])
    with pytest.raises(RelationNotFoundError):
        graph.analyze_blast_radius("pkg/base.py", relations=["nonexistent"])
    with pytest.raises(GraphValidationError, match="max_hops"):
        graph.analyze_blast_radius("pkg/base.py", max_hops=0)
    with pytest.raises(GraphValidationError, match="control characters"):
        graph.analyze_blast_radius("pkg/base.py", id_prefix="pkg/\n")


# ---------------------------------------------------------------------------
# Live MCP Stdio Round-Trip & Frozen Tool Count
# ---------------------------------------------------------------------------


def test_v032_live_stdio_end_to_end_and_frozen_tool_count(tmp_path: Path) -> None:
    async def _run() -> None:
        db_path = tmp_path / "v032_live.json"
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "kg_mcp.server",
                "--db-path",
                str(db_path),
                "--workspace-root",
                str(tmp_path),
            ],
            cwd=str(tmp_path),
            env={**os.environ, "PYTHONPATH": src_dir},
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                assert len(tools_resp.tools) == 20

                await session.call_tool(
                    "kg_upsert_batch",
                    {
                        "nodes": [
                            {"node_id": "pkg/a.py", "node_type": "file", "description": "Module A"},
                            {"node_id": "pkg/b.py", "node_type": "file", "description": "Module B"},
                            {"node_id": "pkg/c.py", "node_type": "file", "description": "Module C"},
                            {"node_id": "tests/t.py", "node_type": "file", "description": "Test T"},
                        ],
                        "edges": [
                            {"source": "pkg/a.py", "target": "pkg/b.py", "relation": "depends_on"},
                            {
                                "source": "pkg/b.py",
                                "target": "pkg/a.py",
                                "relation": "related_to",
                                "metadata": _fb_meta("depends_on"),
                            },
                            {"source": "pkg/c.py", "target": "pkg/a.py", "relation": "depends_on"},
                            {"source": "tests/t.py", "target": "pkg/a.py", "relation": "depends_on"},
                        ],
                    },
                )

                topo = _payload(
                    await session.call_tool("kg_topological_sort", {"relation": "depends_on"})
                )
                assert topo["recorded_cycles_detected"] is True
                assert topo["cycle_groups"] == [["pkg/a.py", "pkg/b.py"]]

                stats = _payload(await session.call_tool("kg_graph_stats", {}))
                assert stats["cycle_fallback_edges_by_relation"] == {"depends_on": 1}

                fp = _payload(
                    await session.call_tool(
                        "kg_find_path",
                        {
                            "source": "pkg/b.py",
                            "target": "pkg/a.py",
                            "relations": ["depends_on"],
                            "include_cycle_fallback": False,
                        },
                    )
                )
                assert fp["found"] is False
                assert fp["cycle_fallback_edges_in_scope"] == 1

                fp_default = _payload(
                    await session.call_tool(
                        "kg_find_path",
                        {"source": "pkg/b.py", "target": "pkg/a.py", "relations": ["depends_on"]},
                    )
                )
                assert fp_default["found"] is True
                assert fp_default["cycle_fallback_edges_used"] == 1

                hubs = _payload(
                    await session.call_tool(
                        "kg_search_nodes",
                        {
                            "node_type": "file",
                            "id_prefix": "pkg/",
                            "neighbor_prefix": "pkg/",
                            "relations": ["depends_on"],
                            "sort_by": "in_degree",
                            "include_description": False,
                            "limit": 5,
                        },
                    )
                )
                assert hubs["matches"][0]["id"] == "pkg/a.py"
                assert hubs["matches"][0]["in_degree"] == 2
                assert hubs["matches"][0]["cycle_fallback_in_degree"] == 1
                assert "description" not in hubs["matches"][0]

                blast = _payload(
                    await session.call_tool(
                        "kg_analyze_blast_radius",
                        {
                            "node_id": "pkg/b.py",
                            "relations": ["depends_on"],
                            "id_prefix": "pkg/",
                            "max_hops": 1,
                        },
                    )
                )
                assert blast["id_prefix"] == "pkg/"
                assert blast["max_hops"] == 1
                assert blast["max_hops_reached"] is True
                assert blast["direct_impacts"] == ["pkg/a.py"]

                # SDK schema bounds reject invalid arguments cleanly
                bad_hops = await session.call_tool(
                    "kg_analyze_blast_radius",
                    {"node_id": "pkg/b.py", "max_hops": 33},
                )
                assert bad_hops.is_error is True
                bad_prefix = await session.call_tool(
                    "kg_search_nodes",
                    {"id_prefix": ""},
                )
                assert bad_prefix.is_error is True

    asyncio.run(_run())


def test_v032_in_process_schema_bounds(tmp_path: Path) -> None:
    mcp, _ctx = create_server(db_path=tmp_path / "bounds.json", workspace_root=tmp_path)

    async def _run() -> None:
        with pytest.raises(ToolError, match="max_hops"):
            await mcp.call_tool("kg_analyze_blast_radius", {"node_id": "a.py", "max_hops": 33})
        with pytest.raises(ToolError, match="id_prefix"):
            await mcp.call_tool("kg_search_nodes", {"id_prefix": ""})

    asyncio.run(_run())
