"""Tests for LayeredKnowledgeGraph cycle detection, sorting, and multi-hop queries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import (
    BatchValidationError,
    CycleDetectedError,
    GraphValidationError,
    NodeNotFoundError,
    NodeType,
    RelationNotFoundError,
    normalize_node_id,
)
from kg_mcp.registry import LayerRegistry
from kg_mcp.storage import GraphStorage


def _make_graph(*nodes: tuple[str, str], strict_types: bool = False) -> LayeredKnowledgeGraph:
    graph = LayeredKnowledgeGraph(strict_types=strict_types)
    for node_id, node_type in nodes:
        graph.add_node(node_id, node_type, description=f"{node_id} ({node_type})")
    return graph


def test_node_and_edge_crud_and_cleanup() -> None:
    graph = _make_graph(("A", "module"), ("B", "module"), ("C", "module"))
    graph.add_edge("A", "B", "depends_on")
    graph.add_edge("B", "C", "depends_on")
    graph.add_edge("A", "C", "calls")

    with pytest.raises(GraphValidationError, match="already exists"):
        graph.add_node("A", "module")

    with pytest.raises(GraphValidationError, match="already exists"):
        graph.add_edge("A", "B", "depends_on")

    removed = graph.remove_node("B")
    assert removed == {
        "removed_node": "B",
        "removed_edges_count": 2,
        "removed_dormant_edges_count": 0,
    }
    assert len(graph.list_nodes()) == 2
    assert [(e.source, e.target, e.relation) for e in graph.list_edges()] == [
        ("A", "C", "calls")
    ]

    graph.remove_edge("A", "C", "calls")
    assert graph.list_edges() == []

    with pytest.raises(NodeNotFoundError):
        graph.get_node("B")

    with pytest.raises(GraphValidationError, match="does not exist"):
        graph.remove_edge("A", "C", "calls")


@pytest.mark.parametrize(
    "acyclic_relation",
    [
        "part_of",
        "inherits_from",
        "implements",
        "depends_on",
        "blocks",
        "calls",
        "causes",
        "supports",
        "supersedes",
    ],
)
def test_per_layer_cycle_rejection_on_all_acyclic_relations(acyclic_relation: str) -> None:
    graph = _make_graph(
        ("N1", "component"),
        ("N2", "component"),
        ("N3", "component"),
    )

    # Self-loop rejection
    with pytest.raises(CycleDetectedError) as self_exc:
        graph.add_edge("N1", "N1", acyclic_relation)
    assert self_exc.value.relation == acyclic_relation
    assert self_exc.value.cycle_path == ["N1", "N1"]

    # Multi-hop cycle rejection: N1 -> N2 -> N3 -> N1
    graph.add_edge("N1", "N2", acyclic_relation)
    graph.add_edge("N2", "N3", acyclic_relation)

    with pytest.raises(CycleDetectedError) as multi_exc:
        graph.add_edge("N3", "N1", acyclic_relation)
    assert multi_exc.value.relation == acyclic_relation
    assert multi_exc.value.cycle_path == ["N3", "N1", "N2", "N3"]
    assert "N3 -> N1 -> N2 -> N3" in str(multi_exc.value)


def test_cross_layer_loop_is_allowed() -> None:
    graph = _make_graph(("Frontend", "component"), ("Backend", "component"))
    graph.add_edge("Frontend", "Backend", "calls")
    graph.add_edge("Backend", "Frontend", "notifies")
    graph.add_edge("Backend", "Frontend", "depends_on")

    edges = {(e.source, e.target, e.relation) for e in graph.list_edges()}
    assert ("Frontend", "Backend", "calls") in edges
    assert ("Backend", "Frontend", "notifies") in edges
    assert ("Backend", "Frontend", "depends_on") in edges


@pytest.mark.parametrize("cyclic_relation", ["notifies", "conflicts_with", "related_to"])
def test_cyclic_relations_allow_mutual_and_self_loops(cyclic_relation: str) -> None:
    graph = _make_graph(("A", "concept"), ("B", "concept"))
    graph.add_edge("A", "B", cyclic_relation)
    graph.add_edge("B", "A", cyclic_relation)
    graph.add_edge("A", "A", cyclic_relation)
    assert len(graph.list_edges()) == 3


def test_strict_types_validation() -> None:
    graph = _make_graph(("issue_1", "issue"), ("mod_1", "module"), strict_types=True)
    # issue cannot inherit_from module under strict_types=True
    with pytest.raises(GraphValidationError, match="not allowed"):
        graph.add_edge("issue_1", "mod_1", "inherits_from")

    # issue depends_on module is allowed
    edge = graph.add_edge("issue_1", "mod_1", "depends_on")
    assert edge.relation == "depends_on"


def test_disabled_pack_relation_is_rejected() -> None:
    registry = LayerRegistry(enabled_packs=["structural"])
    graph = LayeredKnowledgeGraph(registry=registry)
    graph.add_node("A", NodeType.MODULE)
    graph.add_node("B", NodeType.MODULE)

    with pytest.raises(RelationNotFoundError):
        graph.add_edge("A", "B", "depends_on")


def test_topological_sort_deterministic_and_directional() -> None:
    graph = _make_graph(
        ("server.py", "file"),
        ("engine.py", "file"),
        ("storage.py", "file"),
        ("models.py", "file"),
        ("registry.py", "file"),
    )
    # Dependent -> Prerequisite
    graph.add_edge("server.py", "engine.py", "depends_on")
    graph.add_edge("server.py", "storage.py", "depends_on")
    graph.add_edge("storage.py", "engine.py", "depends_on")
    graph.add_edge("engine.py", "registry.py", "depends_on")
    graph.add_edge("engine.py", "models.py", "depends_on")
    graph.add_edge("registry.py", "models.py", "depends_on")

    order = graph.topological_sort("depends_on")
    # Prerequisite-first with sorted tie-break: models.py -> registry.py -> engine.py -> storage.py -> server.py
    assert order == ["models.py", "registry.py", "engine.py", "storage.py", "server.py"]

    # Leaf-to-root for part_of
    graph.add_node("kg_mcp", "module")
    graph.add_edge("models.py", "kg_mcp", "part_of")
    graph.add_edge("engine.py", "kg_mcp", "part_of")
    part_order = graph.topological_sort("part_of")
    assert part_order == ["engine.py", "models.py", "kg_mcp"]

    # Cyclic relations cannot be topologically sorted
    graph.add_edge("engine.py", "models.py", "related_to")
    with pytest.raises(GraphValidationError, match="only defined for acyclic"):
        graph.topological_sort("related_to")


def test_get_ancestors_and_descendants_including_cyclic_safety() -> None:
    graph = _make_graph(("A", "concept"), ("B", "concept"), ("C", "concept"), ("D", "concept"))
    graph.add_edge("A", "B", "part_of")
    graph.add_edge("B", "C", "part_of")
    graph.add_edge("D", "B", "part_of")

    assert graph.get_ancestors("C", "part_of") == ["B", "A", "D"]
    assert graph.get_descendants("A", "part_of") == ["B", "C"]

    # Cyclic layer traversal terminates cleanly without infinite loops
    graph.add_edge("A", "B", "related_to")
    graph.add_edge("B", "A", "related_to")
    assert graph.get_descendants("A", "related_to") == ["B"]
    assert graph.get_ancestors("A", "related_to") == ["B"]


def test_trace_requirement_coverage_detects_gaps_and_full_coverage() -> None:
    graph = _make_graph(
        ("Req_Root", "requirement"),
        ("Req_Auth", "requirement"),
        ("Req_Storage", "requirement"),
        ("Req_Auth_JWT", "requirement"),
        ("auth.py", "file"),
        ("test_auth.py", "file"),
    )
    graph.add_edge("Req_Auth", "Req_Root", "part_of")
    graph.add_edge("Req_Storage", "Req_Root", "part_of")
    graph.add_edge("Req_Auth_JWT", "Req_Auth", "part_of")
    graph.add_edge("auth.py", "Req_Auth_JWT", "implements")
    graph.add_edge("test_auth.py", "Req_Auth_JWT", "supports")

    partial = graph.trace_requirement_coverage("Req_Root")
    assert partial["is_fully_covered"] is False
    assert partial["uncovered_gaps"] == ["Req_Storage"]
    assert partial["covered_requirements"] == ["Req_Auth_JWT"]
    assert partial["coverage_percent"] == 50.0

    # Implement the remaining gap
    graph.add_node("storage.py", "file")
    graph.add_edge("storage.py", "Req_Storage", "implements")

    full = graph.trace_requirement_coverage("Req_Root")
    assert full["is_fully_covered"] is True
    assert full["uncovered_gaps"] == []
    assert full["coverage_percent"] == 100.0


def test_analyze_blast_radius_and_export_context_and_stats() -> None:
    graph = _make_graph(
        ("models.py", "file"),
        ("engine.py", "file"),
        ("server.py", "file"),
        ("SubEngine", "class"),
        ("notes.md", "artifact"),
        ("orphan.py", "file"),
    )
    graph.add_edge("engine.py", "models.py", "depends_on")
    graph.add_edge("server.py", "engine.py", "calls")
    graph.add_edge("SubEngine", "engine.py", "inherits_from")
    # Unrelated edges should NOT appear in blast radius
    graph.add_edge("notes.md", "models.py", "related_to")
    graph.add_edge("models.py", "server.py", "notifies")

    blast = graph.analyze_blast_radius("models.py")
    assert blast["total_affected"] == 3
    assert blast["direct_impacts"] == ["engine.py"]
    assert blast["transitive_impacts"] == ["SubEngine", "server.py"]
    assert blast["counts_by_relation"] == {
        "depends_on": 1,
        "calls": 1,
        "inherits_from": 1,
    }

    ctx_1_hop = graph.export_llm_context("models.py", max_hops=1, relations=["depends_on"])
    assert "# Context Subgraph (ranked and truncated, not exhaustive): models.py (max_hops=1)" in ctx_1_hop
    assert "engine.py --[depends_on]--> models.py" in ctx_1_hop
    assert "server.py" not in ctx_1_hop

    stats = graph.graph_stats()
    assert stats["total_nodes"] == 6
    assert stats["total_edges"] == 5
    assert stats["orphan_nodes"] == ["orphan.py"]


def test_hub_safe_export_llm_context_v2() -> None:
    graph = _make_graph(
        ("pkg", "module"),
        ("src/a.py", "file"),
        ("src/b.py", "file"),
        ("src/c.py", "file"),
        ("src/d.py", "file"),
        ("src/hub_sibling.py", "file"),
    )
    # Hub connections via part_of
    for fn in ("src/a.py", "src/b.py", "src/c.py", "src/d.py", "src/hub_sibling.py"):
        graph.add_edge(fn, "pkg", "part_of")

    # Directional dependency & call chain: d -> b -> a -> c
    graph.add_edge("src/b.py", "src/a.py", "depends_on")
    graph.add_edge("src/d.py", "src/b.py", "depends_on")
    graph.add_edge("src/a.py", "src/c.py", "calls")

    # Excluding part_of prevents hub expansion into src/hub_sibling.py
    hub_free = graph.export_llm_context(
        "src/a.py", max_hops=2, exclude_relations=["part_of"], max_nodes=25
    )
    assert "src/hub_sibling.py" not in hub_free
    assert "pkg" not in hub_free
    assert "src/b.py" in hub_free
    assert "src/c.py" in hub_free
    assert "src/d.py" in hub_free
    assert "Truncated at max_nodes=" not in hub_free

    # Composition of relations + exclude_relations
    filtered = graph.export_llm_context(
        "src/a.py",
        max_hops=2,
        relations=["depends_on", "calls"],
        exclude_relations=["calls"],
    )
    assert "src/c.py" not in filtered
    assert "src/b.py" in filtered

    # Outgoing vs incoming direction
    outgoing_only = graph.export_llm_context(
        "src/a.py", max_hops=2, exclude_relations=["part_of"], direction="outgoing"
    )
    assert "src/c.py" in outgoing_only
    assert "src/b.py" not in outgoing_only

    incoming_only = graph.export_llm_context(
        "src/a.py", max_hops=2, exclude_relations=["part_of"], direction="incoming"
    )
    assert "src/b.py" in incoming_only
    assert "src/d.py" in incoming_only
    assert "src/c.py" not in incoming_only

    # max_nodes truncation
    truncated = graph.export_llm_context(
        "src/a.py", max_hops=2, exclude_relations=["part_of"], max_nodes=2
    )
    assert "## Nodes (2)" in truncated
    assert "Truncated at max_nodes=2 (2 nodes omitted; top omitted: src/c.py, src/d.py)" in truncated


def test_canonical_file_path_normalization() -> None:
    assert normalize_node_id("  ./src\\kg_mcp//./engine.py  ", NodeType.FILE) == "src/kg_mcp/engine.py"
    assert normalize_node_id("  Req_Root  ", NodeType.REQUIREMENT) == "Req_Root"

    graph = LayeredKnowledgeGraph()
    n1 = graph.add_node("./src\\kg_mcp//engine.py", "file", description="Engine")
    n2 = graph.add_node("src/kg_mcp/models.py", "file", description="Models")
    assert n1.id == "src/kg_mcp/engine.py"
    assert n2.id == "src/kg_mcp/models.py"

    # Lookup and edge wiring resolve non-canonical file paths seamlessly
    assert graph.get_node(".\\src/kg_mcp/./engine.py").id == "src/kg_mcp/engine.py"
    edge = graph.add_edge("./src/kg_mcp/engine.py", "src\\kg_mcp\\models.py", "depends_on")
    assert edge.source == "src/kg_mcp/engine.py"
    assert edge.target == "src/kg_mcp/models.py"

    with pytest.raises(GraphValidationError, match="already exists"):
        graph.add_node("src/kg_mcp/engine.py", "file")


def test_upsert_batch_idempotency_and_rollback() -> None:
    graph = _make_graph(("src/a.py", "file"), ("src/b.py", "file"))
    graph.add_edge("src/a.py", "src/b.py", "depends_on", metadata={"v": 1})

    ok_summary = graph.upsert_batch(
        nodes=[
            {
                "node_id": "./src/a.py",
                "node_type": "file",
                "description": "Updated A",
                "metadata": {"owner": "core"},
            },
            {
                "node_id": "src/c.py",
                "node_type": "file",
                "description": "New C",
            },
        ],
        edges=[
            {
                "source": "src/a.py",
                "target": "src/b.py",
                "relation": "depends_on",
                "metadata": {"checked": True},
            },
            {
                "source": "src/b.py",
                "target": "src/c.py",
                "relation": "depends_on",
            },
        ],
    )
    assert ok_summary == {
        "nodes_created": 1,
        "nodes_updated": 1,
        "edges_created": 1,
        "edges_updated": 1,
    }
    assert graph.get_node("src/a.py").description == "Updated A"
    assert graph.get_node("src/a.py").metadata == {"owner": "core"}
    edge_ab = next(e for e in graph.list_edges() if e.source == "src/a.py" and e.target == "src/b.py")
    assert edge_ab.metadata == {"v": 1, "checked": True}

    # Type conflict fails cleanly without mutating graph
    with pytest.raises(BatchValidationError) as type_exc:
        graph.upsert_batch(
            nodes=[{"node_id": "src/new.py", "node_type": "file"}, {"node_id": "src/a.py", "node_type": "module"}],
            edges=[],
        )
    assert type_exc.value.item_kind == "node"
    assert type_exc.value.item_index == 1
    with pytest.raises(NodeNotFoundError):
        graph.get_node("src/new.py")

    # Mid-batch CycleDetectedError rolls back nodes AND earlier edges
    snapshot_nodes = [n.model_dump() for n in graph.list_nodes()]
    snapshot_edges = [e.model_dump() for e in graph.list_edges()]
    with pytest.raises(BatchValidationError) as cyc_exc:
        graph.upsert_batch(
            nodes=[{"node_id": "src/d.py", "node_type": "file"}],
            edges=[
                {"source": "src/c.py", "target": "src/d.py", "relation": "depends_on"},
                {"source": "src/d.py", "target": "src/a.py", "relation": "depends_on"},
            ],
        )
    assert cyc_exc.value.item_kind == "edge"
    assert cyc_exc.value.item_index == 1
    assert isinstance(cyc_exc.value.cause, CycleDetectedError)
    assert cyc_exc.value.cause.cycle_path == ["src/d.py", "src/a.py", "src/b.py", "src/c.py", "src/d.py"]
    assert [n.model_dump() for n in graph.list_nodes()] == snapshot_nodes
    assert [e.model_dump() for e in graph.list_edges()] == snapshot_edges


def test_get_node_details_update_node_and_search_nodes() -> None:
    graph = _make_graph(("src/eng.py", "file"), ("src/mod.py", "file"), ("Req_Fast", "requirement"))
    graph.update_node("src/eng.py", description="Graph Engine", metadata={"team": "Platform", "tier": 1})
    graph.add_edge("src/eng.py", "src/mod.py", "depends_on", metadata={"kind": "import"})

    # Merge vs replace metadata preserves incident edges
    graph.update_node("./src/eng.py", metadata={"status": "ready"}, merge_metadata=True)
    details = graph.get_node_details("src/eng.py")
    assert details["id"] == "src/eng.py"
    assert details["description"] == "Graph Engine"
    assert details["metadata"] == {"team": "Platform", "tier": 1, "status": "ready"}
    assert details["outgoing"] == {"depends_on": [{"target": "src/mod.py", "metadata": {"kind": "import"}}]}
    assert details["incoming"] == {}

    graph.update_node("src/eng.py", metadata={"replaced": True}, merge_metadata=False)
    assert graph.get_node("src/eng.py").metadata == {"replaced": True}

    # Search by id, description, metadata value, and node_type filter
    by_desc = graph.search_nodes(query="engine")
    assert [m["id"] for m in by_desc["matches"]] == ["src/eng.py"]

    by_type = graph.search_nodes(node_type="file", limit=1)
    assert by_type["count"] == 1
    assert by_type["total_matches"] == 2

    graph.update_node("Req_Fast", metadata={"notes": ["CriticalPath"]})
    by_meta = graph.search_nodes(query="criticalpath")
    assert [m["id"] for m in by_meta["matches"]] == ["Req_Fast"]


def test_trace_requirement_coverage_require_tests() -> None:
    graph = _make_graph(
        ("Req_Root", "requirement"),
        ("Req_A", "requirement"),
        ("Req_B", "requirement"),
        ("src/a.py", "file"),
        ("src/b.py", "file"),
        ("tests/test_a.py", "file"),
    )
    graph.add_edge("Req_A", "Req_Root", "part_of")
    graph.add_edge("Req_B", "Req_Root", "part_of")
    graph.add_edge("src/a.py", "Req_A", "implements")
    graph.add_edge("src/b.py", "Req_B", "implements")
    graph.add_edge("tests/test_a.py", "Req_A", "supports")

    impl_only = graph.trace_requirement_coverage("Req_Root", require_tests=False)
    assert impl_only["is_fully_covered"] is True
    assert impl_only["unimplemented_gaps"] == []
    assert impl_only["untested_gaps"] == ["Req_B"]

    with_tests = graph.trace_requirement_coverage("Req_Root", require_tests=True)
    assert with_tests["is_fully_covered"] is False
    assert with_tests["unimplemented_gaps"] == []
    assert with_tests["untested_gaps"] == ["Req_B"]
    assert with_tests["uncovered_gaps"] == ["Req_B"]
    assert with_tests["coverage_percent"] == 50.0


def test_export_llm_context_hub_dampening_and_validation() -> None:
    nodes: list[tuple[str, str]] = [
        ("seed.py", "file"),
        ("bridge_hub.py", "file"),
        ("bridge_low.py", "file"),
        ("z_low_target.py", "file"),
        ("h01_alpha.py", "file"),
    ]
    # Add 18 extra neighbors to bridge_hub.py so its active degree is 20
    # (1 from seed + 1 to h01_alpha + 18 extra = 20).
    for idx in range(2, 20):
        nodes.append((f"h{idx:02d}_hub_leaf.py", "file"))

    graph = _make_graph(*nodes)
    graph.add_edge("seed.py", "bridge_hub.py", "depends_on")
    graph.add_edge("seed.py", "bridge_low.py", "depends_on")
    graph.add_edge("bridge_hub.py", "h01_alpha.py", "depends_on")
    for idx in range(2, 20):
        graph.add_edge("bridge_hub.py", f"h{idx:02d}_hub_leaf.py", "depends_on")
    graph.add_edge("bridge_low.py", "z_low_target.py", "depends_on")

    # Under dampened mode, hop-2 z_low_target.py (via deg=2 bridge) outranks h01_alpha.py (via deg=20 hub)
    dampened_full = graph.export_llm_context("seed.py", max_hops=2, max_nodes=25, ranking_mode="dampened")
    assert dampened_full.index("`z_low_target.py` [file, hop=2]") < dampened_full.index(
        "`h01_alpha.py` [file, hop=2]"
    )
    # Hop-0 and hop-1 stay strictly prioritized ahead of hop-2
    assert dampened_full.index("`seed.py` [file, hop=0]") < dampened_full.index("`bridge_hub.py` [file, hop=1]")
    assert dampened_full.index("`bridge_low.py` [file, hop=1]") < dampened_full.index(
        "`z_low_target.py` [file, hop=2]"
    )

    # Truncated to max_nodes=4: seed + 2 hop-1 bridges + top-1 hop-2 (z_low_target.py)
    dampened_k4 = graph.export_llm_context("seed.py", max_hops=2, max_nodes=4, ranking_mode="dampened")
    assert "`z_low_target.py` [file, hop=2]" in dampened_k4
    assert "`h01_alpha.py`" not in dampened_k4

    # Under bfs mode (and guarded default), alphabetical order picks h01_alpha.py ahead of z_low_target.py
    default_k4 = graph.export_llm_context("seed.py", max_hops=2, max_nodes=4)
    bfs_k4 = graph.export_llm_context("seed.py", max_hops=2, max_nodes=4, ranking_mode="bfs")
    assert default_k4 == bfs_k4
    assert "`h01_alpha.py` [file, hop=2]" in bfs_k4
    assert "`z_low_target.py`" not in bfs_k4

    # Determinism: repeated calls produce byte-identical Markdown
    assert dampened_full == graph.export_llm_context("seed.py", max_hops=2, max_nodes=25, ranking_mode="dampened")

    # 3-hop ordering preserved (0 < 1 < 2 < 3)
    graph.add_node("hop3_leaf.py", "file")
    graph.add_edge("z_low_target.py", "hop3_leaf.py", "depends_on")
    dampened_3hop = graph.export_llm_context("seed.py", max_hops=3, max_nodes=30, ranking_mode="dampened")
    assert "`hop3_leaf.py` [file, hop=3]" in dampened_3hop
    assert dampened_3hop.index("`h01_alpha.py` [file, hop=2]") < dampened_3hop.index(
        "`hop3_leaf.py` [file, hop=3]"
    )

    # Invalid ranking_mode raises GraphValidationError
    with pytest.raises(GraphValidationError, match="ranking_mode"):
        graph.export_llm_context("seed.py", ranking_mode="unknown_mode")  # type: ignore[arg-type]


def test_export_llm_context_multipath_and_actionable_footer() -> None:
    # Diamond / multi-bridge fixture:
    # seed connects to 3 equal-degree bridges (b1, b2, b3, each active degree 2).
    # a_single_target is reached only via b1 (1 bridge).
    # z_multi_target is reached via both b2 and b3 (2 bridges).
    graph = _make_graph(
        ("seed.py", "file"),
        ("b1.py", "file"),
        ("b2.py", "file"),
        ("b3.py", "file"),
        ("a_single_target.py", "file"),
        ("z_multi_target.py", "file"),
    )
    graph.add_edge("seed.py", "b1.py", "depends_on")
    graph.add_edge("seed.py", "b2.py", "depends_on")
    graph.add_edge("seed.py", "b3.py", "depends_on")
    graph.add_edge("b1.py", "a_single_target.py", "depends_on")
    graph.add_edge("b2.py", "z_multi_target.py", "depends_on")
    graph.add_edge("b3.py", "z_multi_target.py", "depends_on")

    # Under dampened (max-bridge), both hop-2 nodes have identical max score -> alphabetical tie-break
    dampened = graph.export_llm_context("seed.py", max_hops=2, max_nodes=5, ranking_mode="dampened")
    assert "`a_single_target.py` [file, hop=2]" in dampened
    assert "`z_multi_target.py`" not in dampened
    assert (
        "Truncated at max_nodes=5 (1 nodes omitted; top omitted: z_multi_target.py)"
        in dampened
    )

    # Under multipath (sum across bridges), z_multi_target.py has 2x score and outranks a_single_target.py
    multipath = graph.export_llm_context("seed.py", max_hops=2, max_nodes=5, ranking_mode="multipath")
    assert "`z_multi_target.py` [file, hop=2]" in multipath
    assert "`a_single_target.py`" not in multipath
    assert (
        "Truncated at max_nodes=5 (1 nodes omitted; top omitted: a_single_target.py)"
        in multipath
    )

    # Actionable footer with > 5 omitted candidates lists exact top 5 in ranking order and stays compact
    footer_graph = _make_graph(("root.py", "file"), ("hub.py", "file"))
    footer_graph.add_edge("root.py", "hub.py", "depends_on")
    for idx in range(7):
        nid = f"m{idx}.py"
        footer_graph.add_node(nid, "file")
        footer_graph.add_edge("hub.py", nid, "depends_on")

    trunc = footer_graph.export_llm_context("root.py", max_hops=2, max_nodes=3, ranking_mode="multipath")
    footer_line = trunc.splitlines()[-1]
    expected_footer = (
        "Truncated at max_nodes=3 "
        "(6 nodes omitted; top omitted: m1.py, m2.py, m3.py, m4.py, m5.py)"
    )
    assert footer_line == expected_footer
    old_footer = "Truncated at max_nodes=3 (additional nodes omitted)"
    overhead_tokens = (len(footer_line) - len(old_footer)) / 4.0
    assert overhead_tokens <= 25.0


def test_export_llm_context_focus_presets_and_parallel_weights() -> None:
    graph = _make_graph(
        ("seed.py", "file"),
        ("a_dep.py", "file"),
        ("b_call.py", "file"),
        ("c_req", "requirement"),
        ("d_part", "module"),
        ("e_inherit", "file"),
        ("z_hop2_req", "requirement"),
        ("y_hop2_run.py", "file"),
    )
    graph.add_edge("seed.py", "a_dep.py", "depends_on")
    graph.add_edge("seed.py", "b_call.py", "calls")
    graph.add_edge("seed.py", "c_req", "implements")
    graph.add_edge("seed.py", "d_part", "part_of")
    graph.add_edge("seed.py", "e_inherit", "inherits_from")
    # Parallel edge on a_dep.py: depends_on + calls (max-weight edge wins)
    graph.add_edge("a_dep.py", "y_hop2_run.py", "depends_on")
    graph.add_edge("b_call.py", "y_hop2_run.py", "calls")
    graph.add_edge("c_req", "z_hop2_req", "supports")

    # default: calls (1.0) & implements (1.0) > inherits_from (0.8) > depends_on (0.5) > part_of (0.4)
    default_md = graph.export_llm_context(
        "seed.py", max_hops=2, max_nodes=20, ranking_mode="multipath", focus="default"
    )
    assert default_md.index("`b_call.py` [file, hop=1]") < default_md.index("`e_inherit` [file, hop=1]")
    assert default_md.index("`e_inherit` [file, hop=1]") < default_md.index("`a_dep.py` [file, hop=1]")
    assert default_md.index("`a_dep.py` [file, hop=1]") < default_md.index("`d_part` [module, hop=1]")

    # runtime: calls (1.0) & depends_on (0.6) outrank implements (0.3) & part_of (0.2)
    runtime_md = graph.export_llm_context(
        "seed.py", max_hops=2, max_nodes=20, ranking_mode="multipath", focus="runtime"
    )
    assert runtime_md.index("`b_call.py` [file, hop=1]") < runtime_md.index("`a_dep.py` [file, hop=1]")
    assert runtime_md.index("`a_dep.py` [file, hop=1]") < runtime_md.index("`c_req` [requirement, hop=1]")
    assert runtime_md.index("`y_hop2_run.py` [file, hop=2]") < runtime_md.index(
        "`z_hop2_req` [requirement, hop=2]"
    )

    # requirements: implements (1.0) & part_of (0.85) outrank calls (0.3) & depends_on (0.3)
    req_md = graph.export_llm_context(
        "seed.py", max_hops=2, max_nodes=20, ranking_mode="multipath", focus="requirements"
    )
    assert req_md.index("`c_req` [requirement, hop=1]") < req_md.index("`d_part` [module, hop=1]")
    assert req_md.index("`d_part` [module, hop=1]") < req_md.index("`b_call.py` [file, hop=1]")
    assert req_md.index("`z_hop2_req` [requirement, hop=2]") < req_md.index(
        "`y_hop2_run.py` [file, hop=2]"
    )

    # impact: depends_on, calls, inherits_from equalized at 1.0 (lexicographical tie-break a_dep < b_call < e_inherit)
    impact_md = graph.export_llm_context(
        "seed.py", max_hops=2, max_nodes=20, ranking_mode="multipath", focus="impact"
    )
    assert impact_md.index("`a_dep.py` [file, hop=1]") < impact_md.index("`b_call.py` [file, hop=1]")
    assert impact_md.index("`b_call.py` [file, hop=1]") < impact_md.index("`e_inherit` [file, hop=1]")

    # Parallel edge max-weight selection: adding calls between seed.py -> a_dep.py raises its default weight to 1.0
    graph.add_edge("seed.py", "a_dep.py", "calls")
    parallel_md = graph.export_llm_context(
        "seed.py", max_hops=1, max_nodes=10, ranking_mode="multipath", focus="default"
    )
    assert parallel_md.index("`a_dep.py` [file, hop=1]") < parallel_md.index("`e_inherit` [file, hop=1]")

    with pytest.raises(GraphValidationError, match="focus"):
        graph.export_llm_context("seed.py", focus="nonexistent_preset")  # type: ignore[arg-type]


def test_export_llm_context_self_audit_requirements_focus_readonly() -> None:
    self_audit_path = Path(__file__).resolve().parent.parent / "self_audit_graph.json"
    before_sha = hashlib.sha256(self_audit_path.read_bytes()).hexdigest()

    graph = LayeredKnowledgeGraph()
    assert GraphStorage(self_audit_path).load(graph) is True

    md_engine = graph.export_llm_context(
        "src/kg_mcp/engine.py",
        max_hops=1,
        max_nodes=25,
        focus="requirements",
    )
    assert md_engine.index("`Req_PerLayerAcyclicity` [requirement, hop=1]") < md_engine.index(
        "`src/kg_mcp/models.py` [file, hop=1]"
    )

    md_req = graph.export_llm_context(
        "Req_PerLayerAcyclicity",
        max_hops=1,
        max_nodes=25,
        focus="requirements",
    )
    assert "`src/kg_mcp/engine.py` [file, hop=1]" in md_req
    assert "`tests/test_engine.py` [file, hop=1]" in md_req

    after_sha = hashlib.sha256(self_audit_path.read_bytes()).hexdigest()
    assert after_sha == before_sha


def test_find_path_shortest_top_k_directions_and_validation() -> None:
    graph = _make_graph(
        ("A", "file"),
        ("B1", "file"),
        ("B2", "file"),
        ("C", "file"),
        ("D", "file"),
        ("ISO", "file"),
    )
    # Two 2-hop paths A -> B1 -> C and A -> B2 -> C, plus parallel edge A --calls--> B1
    graph.add_edge("A", "B1", "depends_on")
    graph.add_edge("A", "B1", "calls")
    graph.add_edge("A", "B2", "depends_on")
    graph.add_edge("B1", "C", "depends_on")
    graph.add_edge("B2", "C", "depends_on")
    # Longer 3-hop path A -> B2 -> D -> C should not appear when shortest is 2
    graph.add_edge("B2", "D", "depends_on")
    graph.add_edge("D", "C", "depends_on")

    # Direct 1-hop path
    one_hop = graph.find_path("A", "B2", relations=["depends_on"])
    assert one_hop == {
        "found": True,
        "source": "A",
        "target": "B2",
        "direction": "outgoing",
        "shortest_hops": 1,
        "paths": [
            {
                "length": 1,
                "nodes": ["A", "B2"],
                "edges": [{"source": "A", "relation": "depends_on", "target": "B2"}],
            }
        ],
        "searched_max_hops": 6,
        "exhausted": False,
    }

    # Same-node 0-hop case
    zero_hop = graph.find_path("A", "A")
    assert zero_hop["found"] is True
    assert zero_hop["shortest_hops"] == 0
    assert zero_hop["paths"] == [{"length": 0, "nodes": ["A"], "edges": []}]

    # Multi-hop deterministic tie-breaking: node sequence first, then relation sequence
    multi = graph.find_path("A", "C", direction="outgoing", max_hops=6, max_paths=3)
    assert multi["found"] is True
    assert multi["shortest_hops"] == 2
    assert len(multi["paths"]) == 3
    assert [p["nodes"] for p in multi["paths"]] == [
        ["A", "B1", "C"],
        ["A", "B1", "C"],
        ["A", "B2", "C"],
    ]
    assert [e["relation"] for e in multi["paths"][0]["edges"]] == ["calls", "depends_on"]
    assert [e["relation"] for e in multi["paths"][1]["edges"]] == ["depends_on", "depends_on"]

    # exclude_relations filtering
    filtered = graph.find_path(
        "A", "C", exclude_relations=["calls"], direction="outgoing", max_paths=3
    )
    assert [p["nodes"] for p in filtered["paths"]] == [
        ["A", "B1", "C"],
        ["A", "B2", "C"],
    ]

    # Incoming direction preserves actual directed edge orientation
    rev = graph.find_path("C", "A", relations=["depends_on"], direction="incoming", max_paths=1)
    assert rev["found"] is True
    assert rev["shortest_hops"] == 2
    assert rev["paths"] == [
        {
            "length": 2,
            "nodes": ["C", "B1", "A"],
            "edges": [
                {"source": "B1", "relation": "depends_on", "target": "C"},
                {"source": "A", "relation": "depends_on", "target": "B1"},
            ],
        }
    ]

    # Both direction traverses mixed edge orientations while preserving true edge orientation
    graph.add_node("E", "file")
    graph.add_edge("E", "D", "calls")  # C <- D <- E
    both = graph.find_path("B2", "E", direction="both", max_paths=1)
    assert both["found"] is True
    assert both["shortest_hops"] == 2
    assert both["paths"][0] == {
        "length": 2,
        "nodes": ["B2", "D", "E"],
        "edges": [
            {"source": "B2", "relation": "depends_on", "target": "D"},
            {"source": "E", "relation": "calls", "target": "D"},
        ],
    }

    # Unreachable returns found=False without exception + compact diagnostics
    unreach = graph.find_path("A", "ISO")
    assert unreach["found"] is False
    assert unreach["source"] == "A"
    assert unreach["target"] == "ISO"
    assert unreach["direction"] == "outgoing"
    assert unreach["shortest_hops"] is None
    assert unreach["paths"] == []
    assert unreach["searched_max_hops"] == 6
    assert unreach["exhausted"] is True
    assert unreach["visited_count"] == 5  # A, B1, B2, C, D
    assert unreach["source_degree"] == 3  # A->B1 (calls), A->B1 (depends_on), A->B2 (depends_on)
    assert unreach["target_degree"] == 0
    assert unreach["reverse_reachable"] is False
    assert "exhausted" in unreach["diagnostic"].lower()
    assert len(json.dumps(unreach)) / 4.0 <= 120.0

    # Reversed-direction unreachable detects reverse_reachable=True
    rev_unreach = graph.find_path("C", "A", relations=["depends_on"], direction="outgoing")
    assert rev_unreach["found"] is False
    assert rev_unreach["exhausted"] is True
    assert rev_unreach["reverse_reachable"] is True
    assert "reverse path exists" in rev_unreach["diagnostic"].lower()
    assert len(json.dumps(rev_unreach)) / 4.0 <= 120.0

    # max_hops limit makes 2-hop unreachable when max_hops=1 (boundary not exhausted)
    too_short = graph.find_path("A", "C", max_hops=1)
    assert too_short["found"] is False
    assert too_short["paths"] == []
    assert too_short["exhausted"] is False
    assert too_short["visited_count"] == 3  # A, B1, B2

    # Validation errors
    with pytest.raises(NodeNotFoundError):
        graph.find_path("MISSING", "A")
    with pytest.raises(RelationNotFoundError):
        graph.find_path("A", "C", relations=["nonexistent_rel"])
    with pytest.raises(RelationNotFoundError):
        graph.find_path("A", "C", exclude_relations=["nonexistent_rel"])
    with pytest.raises(GraphValidationError, match="direction"):
        graph.find_path("A", "C", direction="sideways")  # type: ignore[arg-type]
    with pytest.raises(GraphValidationError, match="max_hops"):
        graph.find_path("A", "C", max_hops=-1)
    with pytest.raises(GraphValidationError, match="max_paths"):
        graph.find_path("A", "C", max_paths=0)


def test_v028_compact_inspection_structural_search_scoped_topo_and_blast() -> None:
    graph = _make_graph(
        ("pkg", "module"),
        ("a.py", "file"),
        ("x.py", "file"),
        ("b.py", "file"),
        ("iso.py", "file"),
        ("a.py:Alpha", "class"),
        ("b.py:Beta", "class"),
    )
    graph.update_node("a.py:Alpha", description="L" * 180)
    graph.add_edge("a.py", "pkg", "part_of", metadata={"managed_by": "ast_sync"})
    graph.add_edge("a.py:Alpha", "a.py", "part_of", metadata={"managed_by": "ast_sync"})
    graph.add_edge("b.py:Beta", "b.py", "part_of", metadata={"managed_by": "ast_sync"})
    # Dependency chain: b.py -> x.py -> a.py (so prerequisite order is a.py, x.py, b.py)
    graph.add_edge("x.py", "a.py", "depends_on", metadata={"managed_by": "ast_sync"})
    graph.add_edge("b.py", "x.py", "depends_on", metadata={"custom": "kept"})
    graph.add_edge("b.py", "a.py", "calls")

    # 1. get_node_details summary vs limited vs full & boilerplate metadata omission
    for idx in range(25):
        leaf = f"leaf_{idx:02d}.py"
        graph.add_node(leaf, "file")
        graph.add_edge(leaf, "a.py", "depends_on", metadata={"managed_by": "ast_sync"})

    summary_det = graph.get_node_details("a.py", include_edges="summary")
    assert summary_det["parent_id"] == "pkg"
    assert summary_det["degree_summary"] == {
        "in": {"calls": 1, "depends_on": 26, "part_of": 1},
        "out": {"part_of": 1},
        "total": 29,
    }
    assert summary_det["incoming"] == {}
    assert summary_det["outgoing"] == {}
    assert summary_det["edges_omitted"] == {"incoming": 28, "outgoing": 1, "total": 29}

    limited_det = graph.get_node_details("a.py", include_edges="limited", edge_limit=3)
    assert sum(len(v) for v in limited_det["incoming"].values()) == 3
    assert limited_det["edges_omitted"] == {"incoming": 25, "outgoing": 0, "total": 25}
    # Boilerplate ast_sync metadata omitted in limited mode
    assert "metadata" not in limited_det["outgoing"]["part_of"][0]

    # Custom metadata retained even in limited mode, and full returns all edges + metadata
    b_limited = graph.get_node_details("b.py", include_edges="limited")
    assert b_limited["outgoing"]["depends_on"] == [{"target": "x.py", "metadata": {"custom": "kept"}}]
    a_full = graph.get_node_details("a.py", include_edges="full")
    assert a_full["edges_omitted"] == {"incoming": 0, "outgoing": 0, "total": 0}
    assert a_full["outgoing"]["part_of"][0]["metadata"] == {"managed_by": "ast_sync"}

    # Filtered relations in get_node_details
    a_calls_only = graph.get_node_details("a.py", relations=["calls"])
    assert list(a_calls_only["incoming"].keys()) == ["calls"]
    assert a_calls_only["outgoing"] == {}

    with pytest.raises(GraphValidationError, match="include_edges"):
        graph.get_node_details("a.py", include_edges="bogus")  # type: ignore[arg-type]
    with pytest.raises(GraphValidationError, match="edge_limit"):
        graph.get_node_details("a.py", edge_limit=-1)

    # 2. search_nodes structural predicates, degree sorting, parent_id, 120-char truncation
    cls_search = graph.search_nodes(node_type="class", sort_by="id")
    assert [m["id"] for m in cls_search["matches"]] == ["a.py:Alpha", "b.py:Beta"]
    assert cls_search["matches"][0]["parent_id"] == "a.py"
    assert len(cls_search["matches"][0]["description"]) == 120
    assert cls_search["matches"][0]["description"].endswith("...")

    high_deg = graph.search_nodes(
        node_type="file", has_relation="depends_on", min_degree=3, sort_by="degree", include_parent=False
    )
    assert high_deg["matches"][0]["id"] == "a.py"
    assert "parent_id" not in high_deg["matches"][0]

    missing_dep = graph.search_nodes(node_type="file", missing_relation="depends_on", max_degree=0)
    assert [m["id"] for m in missing_dep["matches"]] == ["iso.py"]

    with pytest.raises(RelationNotFoundError):
        graph.search_nodes(has_relation="unknown_rel")
    with pytest.raises(GraphValidationError, match="min_degree"):
        graph.search_nodes(min_degree=5, max_degree=2)
    with pytest.raises(GraphValidationError, match="sort_by"):
        graph.search_nodes(sort_by="weight")  # type: ignore[arg-type]

    # 3. topological_sort with subset_nodes preserves transitive ordering (a.py before b.py via x.py)
    scoped = graph.topological_sort("depends_on", subset_nodes=["b.py", "iso.py", "a.py"])
    assert scoped == ["a.py", "b.py", "iso.py"]
    with pytest.raises(NodeNotFoundError):
        graph.topological_sort("depends_on", subset_nodes=["missing.py"])

    # 4. analyze_blast_radius compact=True vs compact=False
    compact_blast = graph.analyze_blast_radius("a.py", compact=True)
    assert "affected_nodes" not in compact_blast
    assert "affected_by_hop" in compact_blast
    # b.py was reached at hop 1 via calls AND via x.py at hop 2 depends_on -> relations includes both
    b_entry = next(x for x in compact_blast["affected_by_hop"]["1"] if x["id"] == "b.py")
    assert b_entry["relations"] == ["calls", "depends_on"]

    verbose_blast = graph.analyze_blast_radius("a.py", compact=False)
    assert "affected_nodes" in verbose_blast
    assert "affected_by_hop" not in verbose_blast


def test_export_llm_context_affinity_ranking_and_validation() -> None:
    nodes = [("seed.py", "file"), ("u1.py", "file"), ("u2.py", "file"), ("local.py", "file"), ("hub.py", "file")]
    nodes.extend((f"sp{i}.py", "file") for i in range(40))
    graph = _make_graph(*nodes)

    # Low-degree bridge u1 connects to both local peer (deg=2) and global hub target (deg=42).
    graph.add_edge("seed.py", "u1.py", "depends_on")
    graph.add_edge("seed.py", "u2.py", "depends_on")
    graph.add_edge("u1.py", "local.py", "depends_on")
    graph.add_edge("u2.py", "local.py", "depends_on")
    graph.add_edge("u1.py", "hub.py", "depends_on")
    graph.add_edge("u2.py", "hub.py", "depends_on")
    for i in range(40):
        graph.add_edge("hub.py", f"sp{i}.py", "depends_on")

    # Under affinity ranking, high target degree of hub.py crushes its score below local.py.
    md = graph.export_llm_context(
        "seed.py",
        max_hops=2,
        max_nodes=5,
        ranking_mode="affinity",
        target_dampening_alpha=0.75,
    )
    assert "`local.py` [file, hop=2]" in md
    if "`hub.py` [file, hop=2]" in md:
        assert md.index("`local.py` [file, hop=2]") < md.index("`hub.py` [file, hop=2]")

    # cycle_fallback_weight validation & boost on related_to cycle_fallback edges
    graph.add_node("cf.py", "file")
    graph.add_edge(
        "seed.py",
        "cf.py",
        "related_to",
        metadata={"managed_by": "ast_sync", "reason": "cycle_fallback", "original_relation": "depends_on"},
    )
    graph.add_node("plain_rel.py", "file")
    graph.add_edge("seed.py", "plain_rel.py", "related_to")
    cf_md = graph.export_llm_context(
        "seed.py",
        max_hops=1,
        max_nodes=10,
        ranking_mode="affinity",
        cycle_fallback_weight=0.9,
    )
    assert cf_md.index("`cf.py` [file, hop=1]") < cf_md.index("`plain_rel.py` [file, hop=1]")

    with pytest.raises(GraphValidationError, match="target_dampening_alpha"):
        graph.export_llm_context("seed.py", ranking_mode="affinity", target_dampening_alpha=-0.1)
    with pytest.raises(GraphValidationError, match="target_dampening_alpha"):
        graph.export_llm_context("seed.py", ranking_mode="affinity", target_dampening_alpha=float("nan"))
    with pytest.raises(GraphValidationError, match="cycle_fallback_weight"):
        graph.export_llm_context("seed.py", ranking_mode="affinity", cycle_fallback_weight=-0.2)
