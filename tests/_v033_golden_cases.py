"""Deterministic fixture graphs and tool-call cases for the v0.3.3 golden-output tests.

``tests/fixtures/v032_golden_responses.json`` holds the responses that ``kg-mcp`` v0.3.2
(commit ``9157cec``) returned for these exact cases. v0.3.3 must reproduce them byte for byte:

* ``cycle_free``: every pre-existing read tool on a graph without ``cycle_fallback`` edges.
* ``cycle``: the traversal tools on a graph with ``cycle_fallback`` edges, called by v0.3.3
  with ``include_cycle_fallback=False`` (v0.3.2 had no such parameter).
"""

from __future__ import annotations

import json
from typing import Any

from kg_mcp.engine import LayeredKnowledgeGraph

AST = {"managed_by": "ast_sync"}


def _fb(original_relation: str = "depends_on") -> dict[str, Any]:
    return {"managed_by": "ast_sync", "reason": "cycle_fallback", "original_relation": original_relation}


def build_cycle_free_graph(graph: LayeredKnowledgeGraph) -> None:
    """A small package with tests/, a class hierarchy, requirements and a manual related_to."""
    files = [
        "pkg/__init__.py",
        "pkg/core.py",
        "pkg/util.py",
        "pkg/io.py",
        "pkg/models.py",
        "tests/test_core.py",
        "examples/demo.py",
    ]
    for fid in files:
        graph.add_node(fid, "file", description=f"Python module {fid}", metadata=dict(AST))
    for cid, desc in (
        ("pkg/models.py:Base", "Base model."),
        ("pkg/models.py:Child", "Child model with Metadata."),
        ("pkg/models.py:GrandChild", "Grand child."),
        ("pkg/models.py:ModelMetadata", "Metadata holder."),
    ):
        graph.add_node(cid, "class", description=desc, metadata=dict(AST))
    graph.add_node("REQ-1", "requirement", description="Core must work.")
    graph.add_node("REQ-1.1", "requirement", description="Util must work.")

    for src, tgt in (
        ("pkg/core.py", "pkg/__init__.py"),
        ("pkg/util.py", "pkg/__init__.py"),
        ("pkg/io.py", "pkg/__init__.py"),
        ("pkg/core.py", "pkg/util.py"),
        ("pkg/io.py", "pkg/util.py"),
        ("pkg/models.py", "pkg/core.py"),
        ("tests/test_core.py", "pkg/core.py"),
        ("tests/test_core.py", "pkg/__init__.py"),
        ("examples/demo.py", "pkg/__init__.py"),
    ):
        graph.add_edge(src, tgt, "depends_on", metadata=dict(AST))
    for cid in (
        "pkg/models.py:Base",
        "pkg/models.py:Child",
        "pkg/models.py:GrandChild",
        "pkg/models.py:ModelMetadata",
    ):
        graph.add_edge(cid, "pkg/models.py", "part_of", metadata=dict(AST))
    graph.add_edge("pkg/models.py:Child", "pkg/models.py:Base", "inherits_from", metadata=dict(AST))
    graph.add_edge(
        "pkg/models.py:GrandChild", "pkg/models.py:Child", "inherits_from", metadata=dict(AST)
    )
    graph.add_edge("REQ-1.1", "REQ-1", "part_of")
    graph.add_edge("pkg/core.py", "REQ-1", "implements")
    graph.add_edge("pkg/util.py", "REQ-1.1", "implements")
    graph.add_edge("pkg/io.py", "pkg/models.py", "related_to", metadata={"note": "manual"})


def build_cycle_graph(graph: LayeredKnowledgeGraph) -> None:
    """The cycle-free graph plus two recorded import cycles stored as cycle_fallback edges."""
    build_cycle_free_graph(graph)
    graph.add_node("pkg/platform.py", "file", description="Platform probe.", metadata=dict(AST))
    graph.add_edge("pkg/__init__.py", "pkg/platform.py", "depends_on", metadata=dict(AST))
    # platform.py -> __init__.py would close a cycle: stored as related_to(cycle_fallback).
    graph.add_edge("pkg/platform.py", "pkg/__init__.py", "related_to", metadata=_fb())
    # util.py -> io.py would close io -> util -> io.
    graph.add_edge("pkg/util.py", "pkg/io.py", "related_to", metadata=_fb())


INIT = "pkg/__init__.py"

#: (tool, arguments) for the cycle-free graph. Covers every pre-existing read tool.
CYCLE_FREE_CASES: list[tuple[str, dict[str, Any]]] = [
    ("kg_list_schema", {}),
    ("kg_graph_stats", {}),
    ("kg_get_node", {"node_id": INIT}),
    ("kg_get_node", {"node_id": INIT, "include_edges": "summary"}),
    ("kg_get_node", {"node_id": "pkg/models.py:Base", "include_edges": "full"}),
    ("kg_get_node", {"node_id": "pkg/core.py", "relations": ["depends_on"], "edge_limit": 1}),
    ("kg_search_nodes", {}),
    ("kg_search_nodes", {"query": "metadata"}),
    ("kg_search_nodes", {"query": "Metadata", "node_type": "class", "id_prefix": "pkg/"}),
    ("kg_search_nodes", {"relations": ["depends_on"], "sort_by": "in_degree", "limit": 3}),
    (
        "kg_search_nodes",
        {"relations": ["depends_on"], "id_prefix": "pkg/", "sort_by": "in_degree", "limit": 3},
    ),
    (
        "kg_search_nodes",
        {
            "relations": ["depends_on"],
            "id_prefix": "pkg/",
            "neighbor_prefix": "pkg/",
            "sort_by": "in_degree",
            "limit": 3,
            "include_description": False,
        },
    ),
    ("kg_search_nodes", {"sort_by": "degree", "min_degree": 2, "include_parent": False}),
    ("kg_search_nodes", {"relations": ["depends_on", "related_to"], "sort_by": "out_degree"}),
    ("kg_search_nodes", {"has_relation": "inherits_from", "missing_relation": "implements"}),
    ("kg_get_ancestors", {"node_id": INIT, "relation": "depends_on"}),
    ("kg_get_ancestors", {"node_id": "pkg/models.py:Base", "relation": "inherits_from"}),
    ("kg_get_descendants", {"node_id": "pkg/models.py", "relation": "depends_on"}),
    ("kg_get_descendants", {"node_id": "pkg/models.py:GrandChild", "relation": "inherits_from"}),
    ("kg_get_descendants", {"node_id": "pkg/io.py", "relation": "related_to"}),
    ("kg_analyze_blast_radius", {"node_id": INIT}),
    ("kg_analyze_blast_radius", {"node_id": INIT, "compact": False}),
    ("kg_analyze_blast_radius", {"node_id": INIT, "id_prefix": "pkg/", "max_hops": 1}),
    ("kg_analyze_blast_radius", {"node_id": "pkg/util.py", "relations": ["depends_on"]}),
    ("kg_find_path", {"source": "pkg/models.py", "target": INIT}),
    ("kg_find_path", {"source": "pkg/models.py", "target": INIT, "relations": ["depends_on"]}),
    ("kg_find_path", {"source": INIT, "target": "pkg/models.py"}),
    ("kg_find_path", {"source": INIT, "target": "pkg/models.py", "direction": "incoming"}),
    ("kg_find_path", {"source": "pkg/io.py", "target": "pkg/core.py", "direction": "both"}),
    ("kg_find_path", {"source": "examples/demo.py", "target": "pkg/util.py", "max_hops": 1}),
    ("kg_topological_sort", {"relation": "depends_on"}),
    ("kg_topological_sort", {"relation": "depends_on", "subset_nodes": [INIT, "pkg/core.py"]}),
    ("kg_trace_requirement_coverage", {"requirement_id": "REQ-1"}),
    ("kg_export_context", {"seed_node_id": "pkg/core.py"}),
    ("kg_export_context", {"seed_node_id": INIT, "ranking_mode": "affinity", "max_nodes": 5}),
]

#: (tool, arguments) for the cycle graph; v0.3.3 adds include_cycle_fallback=False.
CYCLE_CASES: list[tuple[str, dict[str, Any]]] = [
    ("kg_search_nodes", {"relations": ["depends_on"], "sort_by": "in_degree", "limit": 4}),
    (
        "kg_search_nodes",
        {"relations": ["depends_on"], "id_prefix": "pkg/", "neighbor_prefix": "pkg/", "sort_by": "in_degree"},
    ),
    ("kg_search_nodes", {"relations": ["depends_on"], "sort_by": "out_degree", "min_degree": 1}),
    ("kg_get_ancestors", {"node_id": INIT, "relation": "depends_on"}),
    ("kg_get_ancestors", {"node_id": "pkg/io.py", "relation": "depends_on"}),
    ("kg_get_descendants", {"node_id": "pkg/platform.py", "relation": "depends_on"}),
    ("kg_get_descendants", {"node_id": "pkg/util.py", "relation": "depends_on"}),
    ("kg_analyze_blast_radius", {"node_id": INIT}),
    ("kg_analyze_blast_radius", {"node_id": "pkg/platform.py", "compact": False}),
    ("kg_find_path", {"source": "pkg/platform.py", "target": INIT, "relations": ["depends_on"]}),
    ("kg_find_path", {"source": "pkg/util.py", "target": "pkg/io.py", "relations": ["depends_on"]}),
    ("kg_find_path", {"source": "pkg/platform.py", "target": "pkg/util.py"}),
]


def case_key(tool: str, args: dict[str, Any]) -> str:
    """Stable key for a (tool, arguments) case."""
    return f"{tool} {json.dumps(args, sort_keys=True)}"


def canonical(payload: Any) -> str:
    """Byte-level representation used for the golden comparison (key order preserved)."""
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
