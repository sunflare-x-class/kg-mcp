"""v0.4.4-b: the shallow graph copy shares Node and Edge objects, so none may ever be edited in place.

Three kinds of enforcement: every graph operation run on a shallow copy leaves the original's
objects as they were; the read tools do not touch the graph's objects; and no source file assigns
to, or calls a mutating method on, the fields of a node or edge.
"""

from __future__ import annotations

import ast
import asyncio
import copy
from pathlib import Path
from typing import Any

import pytest

import kg_mcp
from kg_mcp import ast_sync
from kg_mcp.ast_sync import apply_sync_scan, scan_python_project, sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.server import create_server
from kg_mcp.storage import GraphStorage
from tests._v044_refresh_helpers import object_snapshot, objects_unchanged

FILES = {
    "pkg/__init__.py": "",
    "pkg/a.py": "from pkg import b\nclass A(b.B):\n    '''A.'''\n",
    "pkg/b.py": "class B:\n    '''B.'''\n",
    "pkg/c.py": "from pkg.a import A\nclass C(A):\n    pass\n",
}


def _graph(tmp_path: Path) -> tuple[LayeredKnowledgeGraph, Path]:
    root = tmp_path / "repo"
    for rel, text in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    graph = LayeredKnowledgeGraph(strict_types=True)
    sync_python_project(graph, GraphStorage(tmp_path / "g.json"), root, prune=True)
    graph.add_node("REQ-1", "requirement", "manual", metadata={"owner": "me", "tags": ["a", "b"]})
    graph.add_edge("pkg/a.py:A", "REQ-1", "implements", metadata={"note": {"deep": [1, 2]}})
    graph.add_edge("pkg/a.py", "pkg/c.py", "related_to", metadata={"note": "x"})
    graph.update_node("pkg/a.py", metadata={"extra": {"k": [1]}})
    return graph, root


def test_shares_objects_but_owns_containers(tmp_path: Path) -> None:
    graph, _root = _graph(tmp_path)
    shallow = graph.clone_shallow()
    assert shallow is not graph and shallow.lock is not graph.lock
    assert shallow._nodes is not graph._nodes and shallow._edges is not graph._edges
    assert all(shallow._nodes[k] is v for k, v in graph._nodes.items())
    assert all(shallow._edges[k] is v for k, v in graph._edges.items())
    assert shallow._outgoing["part_of"] is not graph._outgoing["part_of"]
    shallow.add_node("X", "requirement", "x")
    assert "X" not in graph._nodes and shallow.revision == graph.revision + 1
    deep = graph.clone()
    assert all(deep._nodes[k] is not v for k, v in graph._nodes.items())


@pytest.mark.parametrize(
    "operation",
    [
        lambda g: g.add_node("NEW", "requirement", "new", metadata={"a": 1}),
        lambda g: g.update_node("REQ-1", description="changed"),
        lambda g: g.update_node("REQ-1", metadata={"owner": "you", "added": [1]}),
        lambda g: g.update_node("REQ-1", metadata={"only": 1}, merge_metadata=False),
        lambda g: g.update_node("pkg/a.py", metadata={"extra": {"k": [2]}}),
        lambda g: g.update_node("pkg/b.py", metadata={"status": "missing_on_disk", "managed_by": "ast_sync"}, merge_metadata=False),
        lambda g: g.add_edge("pkg/b.py", "REQ-1", "implements", metadata={"m": [1]}),
        lambda g: g.remove_edge("pkg/a.py:A", "REQ-1", "implements"),
        lambda g: g.remove_node("REQ-1"),
        lambda g: g.remove_node("pkg/c.py"),
        lambda g: g.relink_node("pkg/a.py:A", "pkg/c.py:C"),
        lambda g: g.upsert_batch(
            nodes=[{"node_id": "REQ-1", "node_type": "requirement", "description": "again", "metadata": {"z": 1}}],
            edges=[{"source": "pkg/b.py", "target": "REQ-1", "relation": "supports", "metadata": {"q": {"r": 1}}}],
        ),
        lambda g: ast_sync._upsert_edge_in_place(g, "pkg/a.py", "pkg/c.py", "related_to", {"note": "y", "more": 1}),
        lambda g: ast_sync._upsert_edge_in_place(g, "pkg/c.py", "pkg/b.py", "depends_on", {"managed_by": "ast_sync"}),
        lambda g: ast_sync._apply_nodes_in_place(
            g, [{"node_id": "pkg/b.py", "node_type": "file", "description": "d", "metadata": {"managed_by": "ast_sync"}}]
        ),
        lambda g: ast_sync._apply_nodes_in_place(
            g, [{"node_id": "REQ-1", "node_type": "requirement", "description": "filled", "_manual_fill": True}]
        ),
        lambda g: g.seal_ast_scan(None),
    ],
)
def test_no_operation_edits_a_shared_object(tmp_path: Path, operation: Any) -> None:
    graph, _root = _graph(tmp_path)
    snapshot = object_snapshot(graph)
    shallow = graph.clone_shallow()
    operation(shallow)
    assert objects_unchanged(snapshot) == []
    metadata_before = {k: copy.deepcopy(v.metadata) for k, v in graph._nodes.items()}
    operation(graph.clone_shallow())
    assert {k: v.metadata for k, v in graph._nodes.items()} == metadata_before


def test_a_whole_sync_on_a_shallow_copy_leaves_the_original_alone(tmp_path: Path) -> None:
    graph, root = _graph(tmp_path)
    (root / "pkg" / "b.py").write_text("class Other:\n    pass\n", encoding="utf-8")
    (root / "pkg" / "d.py").write_text("import pkg.c\n", encoding="utf-8")
    snapshot = object_snapshot(graph)
    shallow = graph.clone_shallow()
    result = apply_sync_scan(shallow, None, scan_python_project(root), prune=True, dry_run=False)
    assert result["changed"] is True
    assert objects_unchanged(snapshot) == []


def test_read_tools_do_not_edit_graph_objects(tmp_path: Path) -> None:
    graph, root = _graph(tmp_path)
    GraphStorage(tmp_path / "t.json").save(graph)
    mcp, ctx = create_server(db_path=tmp_path / "t.json", workspace_root=root, read_only=True)
    snapshot = object_snapshot(ctx.graph)
    calls: list[tuple[str, dict[str, Any]]] = [
        ("kg_get_node", {"node_id": "pkg/a.py"}),
        ("kg_get_node", {"node_ids": ["pkg/a.py", "REQ-1", "pkg/a.py:A"]}),
        ("kg_get_node", {"node_id": "REQ-1", "edge_limit": 5}),
        ("kg_search_nodes", {"query": "pkg"}),
        ("kg_search_nodes", {"query": "A", "node_type": "class"}),
        ("kg_importers", {"node_id": "pkg/b.py", "transitive": True}),
        ("kg_imports", {"node_id": "pkg/c.py", "transitive": True}),
        ("kg_subclasses", {"node_id": "pkg/b.py:B", "transitive": True}),
        ("kg_bases", {"node_id": "pkg/c.py:C", "transitive": True}),
        ("kg_rank", {"by": "importers"}),
        ("kg_packages", {}),
        ("kg_topological_sort", {"relation": "depends_on"}),
        ("kg_analyze_blast_radius", {"node_id": "pkg/b.py"}),
        ("kg_analyze_blast_radius", {"node_id": "pkg/a.py", "compact": False}),
        ("kg_graph_stats", {}),
        ("kg_find_path", {"source": "pkg/c.py", "target": "pkg/b.py"}),
        ("kg_trace_requirement_coverage", {"requirement_id": "REQ-1"}),
        ("kg_export_context", {"seed_node_id": "pkg/a.py"}),
        ("kg_read_symbol", {"symbol": "A"}),
        ("kg_list_schema", {}),
    ]
    for name, args in calls:
        asyncio.run(mcp.call_tool(name, args))
        assert objects_unchanged(snapshot) == [], name


_FIELDS = {"metadata", "description", "type", "id", "source", "target", "relation"}
_MUTATORS = {"update", "pop", "clear", "setdefault", "popitem", "append", "extend", "remove", "add", "discard"}


def _targets(node: ast.AST) -> list[ast.expr]:
    if isinstance(node, ast.Assign):
        return list(node.targets)
    if isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        return [node.target]
    if isinstance(node, ast.Delete):
        return list(node.targets)
    return []


def _is_field(expr: ast.AST) -> bool:
    return isinstance(expr, ast.Attribute) and expr.attr in _FIELDS and not (
        isinstance(expr.value, ast.Name) and expr.value.id in {"self", "cls"}
    )


def _offenders(tree: ast.AST, name: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        for target in _targets(node):
            inner = target.value if isinstance(target, ast.Subscript) else target
            if _is_field(inner):
                found.append(f"{name}:{node.lineno} assigns {ast.unparse(target)}")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _MUTATORS
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "metadata"
            and not (isinstance(node.func.value.value, ast.Name) and node.func.value.value.id in {"self", "cls"})
        ):
            found.append(f"{name}:{node.lineno} calls {ast.unparse(node.func)}")
    return found


def test_the_source_check_sees_what_it_looks_for() -> None:
    bad = ast.parse(
        "node.metadata['k'] = 1\nedge.metadata = {}\nnode.description += 'x'\n"
        "node.metadata.update(a=1)\ndel node.metadata['k']\nok = {**node.metadata}\nself.metadata = {}\n"
    )
    assert len(_offenders(bad, "x.py")) == 5


def test_no_source_edits_node_or_edge_fields_in_place() -> None:
    src = Path(kg_mcp.__file__).parent
    offenders: list[str] = []
    for path in sorted(src.rglob("*.py")):
        offenders += _offenders(ast.parse(path.read_text(encoding="utf-8")), path.name)
    assert offenders == [], offenders
