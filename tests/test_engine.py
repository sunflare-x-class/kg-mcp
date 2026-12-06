"""Tests for LayeredKnowledgeGraph cycle detection, sorting, and multi-hop queries."""

from __future__ import annotations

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
    assert removed == {"removed_node": "B", "removed_edges_count": 2}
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
    assert "# Context Subgraph: models.py (max_hops=1)" in ctx_1_hop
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
    assert "Truncated at max_nodes=2 (additional nodes omitted)" in truncated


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
