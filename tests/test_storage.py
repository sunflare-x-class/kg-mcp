"""Tests for atomic JSON persistence and snapshotting."""

from __future__ import annotations

import asyncio
import json
import os
import stat as stat_module
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import CycleDetectedError, GraphValidationError
from kg_mcp.registry import LayerRegistry
from kg_mcp.server import create_server
from kg_mcp.storage import _UMASK, GraphStorage


def test_json_round_trip_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "graph_state.json"
    storage = GraphStorage(db_file)

    graph = LayeredKnowledgeGraph()
    graph.add_node("A", "module", description="Module A", metadata={"owner": "core"})
    graph.add_node("B", "module", description="Module B")
    graph.add_edge("A", "B", "depends_on", metadata={"weight": 1})
    graph.add_edge("B", "A", "notifies")

    saved_path = storage.save(graph)
    assert saved_path == db_file
    assert db_file.exists()

    # Ensure no leftover temp files remain in tmp_path
    tmp_leftovers = [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]
    assert tmp_leftovers == []

    # Load into fresh graph instance
    reloaded = LayeredKnowledgeGraph()
    assert storage.load(reloaded) is True
    assert [(n.id, n.type.value, n.metadata) for n in reloaded.list_nodes()] == [
        ("A", "module", {"owner": "core"}),
        ("B", "module", {}),
    ]
    assert [(e.source, e.target, e.relation, e.metadata) for e in reloaded.list_edges()] == [
        ("A", "B", "depends_on", {"weight": 1}),
        ("B", "A", "notifies", {}),
    ]


def test_load_missing_file_returns_false(tmp_path: Path) -> None:
    storage = GraphStorage(tmp_path / "does_not_exist.json")
    graph = LayeredKnowledgeGraph()
    assert storage.load(graph) is False


def test_atomic_write_preserves_existing_file_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "kg.json"
    storage = GraphStorage(db_file)

    graph = LayeredKnowledgeGraph()
    graph.add_node("Initial", "module")
    storage.save(graph)
    original_content = db_file.read_text(encoding="utf-8")

    def failing_replace(_src: str | Path, _dst: str | Path) -> None:
        raise OSError("simulated disk failure during replace")

    monkeypatch.setattr("kg_mcp.storage.os.replace", failing_replace)
    graph.add_node("Unsaved", "module")
    with pytest.raises(OSError, match="simulated disk failure"):
        storage.save(graph)

    assert db_file.read_text(encoding="utf-8") == original_content
    tmp_leftovers = [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]
    assert tmp_leftovers == []


def test_load_rejects_tampered_cyclic_json_and_supports_snapshots(tmp_path: Path) -> None:
    db_file = tmp_path / "tampered.json"
    payload = {
        "schema_version": 1,
        "nodes": [
            {"id": "A", "type": "file", "description": "", "metadata": {}},
            {"id": "B", "type": "file", "description": "", "metadata": {}},
        ],
        "edges": [
            {"source": "A", "target": "B", "relation": "depends_on", "metadata": {}},
            {"source": "B", "target": "A", "relation": "depends_on", "metadata": {}},
        ],
    }
    db_file.write_text(json.dumps(payload), encoding="utf-8")

    storage = GraphStorage(db_file)
    graph = LayeredKnowledgeGraph()
    with pytest.raises(GraphValidationError, match="Cycle detected"):
        storage.load(graph)

    clean_graph = LayeredKnowledgeGraph(registry=LayerRegistry(enabled_packs=["structural"]))
    clean_graph.add_node("X", "file")
    snap_path = storage.create_snapshot(clean_graph, snapshot_dir=tmp_path / "snaps")
    assert snap_path.exists()
    snap_data = json.loads(snap_path.read_text(encoding="utf-8"))
    assert snap_data["active_packs"] == ["structural"]
    assert snap_data["nodes"][0]["id"] == "X"


# ---------------------------------------------------------------------------
# v0.3.1-c: dormant edges, strict-type grandfathering, load hardening (H4, L14)
# ---------------------------------------------------------------------------


def _write_db(
    path: Path, nodes: list[dict[str, Any]], edges: list[dict[str, Any]], **extra: Any
) -> None:
    payload = {"schema_version": 1, "nodes": nodes, "edges": edges, **extra}
    path.write_text(json.dumps(payload), encoding="utf-8")


def _node(nid: str, ntype: str) -> dict[str, Any]:
    return {"id": nid, "type": ntype, "description": "", "metadata": {}}


def _edge(src: str, tgt: str, rel: str, **meta: Any) -> dict[str, Any]:
    return {"source": src, "target": tgt, "relation": rel, "metadata": dict(meta)}


def test_load_under_layer_subset_preserves_dormant_edges(tmp_path: Path) -> None:
    db = tmp_path / "g.json"
    full = LayeredKnowledgeGraph()
    full.add_node("pkg", "module")
    full.add_node("a.py", "file")
    full.add_node("b.py", "file")
    full.add_edge("a.py", "pkg", "part_of")
    full.add_edge("a.py", "b.py", "depends_on")
    GraphStorage(db).save(full)

    subset = LayeredKnowledgeGraph(registry=LayerRegistry(enabled_packs=["structural"]))
    assert GraphStorage(db).load(subset) is True
    assert all(e.relation != "depends_on" for e in subset.list_edges())
    assert subset.graph_stats()["dormant_edges_by_relation"] == {"depends_on": 1}

    GraphStorage(db).save(subset)
    reloaded = LayeredKnowledgeGraph()
    GraphStorage(db).load(reloaded)
    assert ("a.py", "b.py", "depends_on") in {
        (e.source, e.target, e.relation) for e in reloaded.list_edges()
    }
    assert "dormant_edges_by_relation" not in reloaded.graph_stats()


def test_unknown_relation_preserved_and_round_tripped(tmp_path: Path) -> None:
    db = tmp_path / "g.json"
    edges = [
        _edge("a", "b", "calls"),
        _edge("a", "b", "frobnicates", weight=3, note="x"),
    ]
    _write_db(db, [_node("a", "component"), _node("b", "component")], edges)

    graph = LayeredKnowledgeGraph()
    assert GraphStorage(db).load(graph) is True
    assert [e.relation for e in graph.list_edges()] == ["calls"]
    assert graph.graph_stats()["dormant_edges_by_relation"] == {"frobnicates": 1}

    out = tmp_path / "out.json"
    GraphStorage(out).save(graph)
    original_edges = json.loads(db.read_text(encoding="utf-8"))["edges"]
    saved_edges = json.loads(out.read_text(encoding="utf-8"))["edges"]
    expected = sorted(original_edges, key=lambda e: (e["relation"], e["source"], e["target"]))
    assert json.dumps(saved_edges) == json.dumps(expected)


def test_remove_node_drops_incident_dormant_edges(tmp_path: Path) -> None:
    db = tmp_path / "g.json"
    _write_db(
        db,
        [_node("a.py", "file"), _node("b.py", "file"), _node("pkg", "module")],
        [_edge("a.py", "b.py", "depends_on"), _edge("a.py", "pkg", "part_of")],
    )
    graph = LayeredKnowledgeGraph(registry=LayerRegistry(enabled_packs=["structural"]))
    GraphStorage(db).load(graph)
    removed = graph.remove_node("b.py")
    assert removed["removed_dormant_edges_count"] == 1
    assert removed["removed_edges_count"] == 0

    GraphStorage(db).save(graph)
    saved = json.loads(db.read_text(encoding="utf-8"))
    node_ids = {n["id"] for n in saved["nodes"]}
    assert saved["edges"]
    for edge in saved["edges"]:
        assert edge["source"] in node_ids and edge["target"] in node_ids


def test_strict_types_grandfathers_existing_violations(tmp_path: Path) -> None:
    db = tmp_path / "g.json"
    _write_db(
        db,
        [_node("i", "issue"), _node("f", "file"), _node("g", "file")],
        [_edge("i", "f", "calls")],
        strict_types=False,
    )
    graph = LayeredKnowledgeGraph(strict_types=True)
    assert GraphStorage(db).load(graph) is True
    violations = graph.graph_stats()["strict_type_violations"]
    assert violations["count"] == 1
    assert violations["examples"][0]["source"] == "i"
    assert violations["examples"][0]["relation"] == "calls"

    with pytest.raises(GraphValidationError, match="not allowed"):
        graph.add_edge("i", "g", "calls")


def test_load_malformed_node_entry_is_graph_validation_error(tmp_path: Path) -> None:
    db = tmp_path / "g.json"
    _write_db(db, [{"type": "file"}], [])
    with pytest.raises(GraphValidationError, match="index 0"):
        GraphStorage(db).load(LayeredKnowledgeGraph())


def test_load_newer_schema_version_rejected(tmp_path: Path) -> None:
    db = tmp_path / "g.json"
    db.write_text(json.dumps({"schema_version": 999, "nodes": [], "edges": []}), encoding="utf-8")
    with pytest.raises(GraphValidationError, match="newer than supported"):
        GraphStorage(db).load(LayeredKnowledgeGraph())
    db.write_text(json.dumps({"schema_version": "1", "nodes": [], "edges": []}), encoding="utf-8")
    with pytest.raises(GraphValidationError, match="schema_version"):
        GraphStorage(db).load(LayeredKnowledgeGraph())


def test_load_failure_leaves_graph_empty(tmp_path: Path) -> None:
    db = tmp_path / "g.json"
    _write_db(
        db,
        [_node("A", "file"), _node("B", "file")],
        [_edge("A", "B", "depends_on"), _edge("B", "A", "depends_on")],
    )
    graph = LayeredKnowledgeGraph()
    with pytest.raises(CycleDetectedError):
        GraphStorage(db).load(graph)
    assert graph.list_nodes() == []
    assert graph.list_edges() == []
    assert graph.graph_stats()["total_nodes"] == 0


def test_load_requires_empty_graph(tmp_path: Path) -> None:
    db = tmp_path / "g.json"
    _write_db(db, [_node("A", "file")], [])
    graph = LayeredKnowledgeGraph()
    graph.add_node("existing", "file")
    with pytest.raises(GraphValidationError, match="requires an empty graph"):
        GraphStorage(db).load(graph)


def test_snapshots_same_second_do_not_collide(tmp_path: Path) -> None:
    storage = GraphStorage(tmp_path / "g.json")
    graph = LayeredKnowledgeGraph()
    graph.add_node("X", "file")
    first = storage.create_snapshot(graph, snapshot_dir=tmp_path / "snaps")
    second = storage.create_snapshot(graph, snapshot_dir=tmp_path / "snaps")
    assert first != second
    assert first.exists() and second.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_save_preserves_existing_file_mode(tmp_path: Path) -> None:
    graph = LayeredKnowledgeGraph()
    graph.add_node("X", "file")
    db = tmp_path / "g.json"
    GraphStorage(db).save(graph)
    os.chmod(db, 0o640)
    GraphStorage(db).save(graph)
    assert stat_module.S_IMODE(db.stat().st_mode) == 0o640

    fresh = tmp_path / "fresh.json"
    GraphStorage(fresh).save(graph)
    assert stat_module.S_IMODE(fresh.stat().st_mode) == 0o666 & ~_UMASK


def _strict_violation_db(tmp_path: Path) -> Path:
    db = tmp_path / "viol.json"
    _write_db(
        db,
        [_node("i", "issue"), _node("f", "file")],
        [_edge("i", "f", "calls")],
        strict_types=False,
    )
    return db


async def _tool(mcp: Any, name: str, args: dict[str, Any] | None = None) -> Any:
    raw = await mcp.call_tool(name, args or {})
    structured = getattr(raw, "structuredContent", None)
    if structured is not None:
        if isinstance(structured, dict) and set(structured) == {"result"}:
            return structured["result"]
        return structured
    text = "\n".join(b.text for b in raw.content if getattr(b, "type", None) == "text")
    return json.loads(text)


def _delete_args(delete_tool: str) -> dict[str, Any]:
    if delete_tool == "kg_remove_edge":
        return {"source": "i", "target": "f", "relation": "calls"}
    return {"node_id": "i"}


@pytest.mark.parametrize("delete_tool", ["kg_remove_edge", "kg_remove_node"])
def test_deleting_violating_edge_clears_strict_violation(tmp_path: Path, delete_tool: str) -> None:
    async def _run() -> None:
        mcp, _ctx = create_server(db_path=_strict_violation_db(tmp_path), strict_types=True)
        stats = await _tool(mcp, "kg_graph_stats")
        assert stats["strict_type_violations"]["count"] == 1

        assert (await _tool(mcp, delete_tool, _delete_args(delete_tool)))["ok"] is True
        stats = await _tool(mcp, "kg_graph_stats")
        assert "strict_type_violations" not in stats

    asyncio.run(_run())


@pytest.mark.parametrize("delete_tool", ["kg_remove_edge", "kg_remove_node"])
def test_rolled_back_delete_restores_strict_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delete_tool: str
) -> None:
    async def _run() -> None:
        mcp, ctx = create_server(db_path=_strict_violation_db(tmp_path), strict_types=True)
        before = (await _tool(mcp, "kg_graph_stats"))["strict_type_violations"]

        def failing_save(_graph: Any) -> Path:
            raise OSError("disk full")

        monkeypatch.setattr(ctx.storage, "save", failing_save)
        result = await _tool(mcp, delete_tool, _delete_args(delete_tool))
        assert result["error_type"] == "PersistenceError"
        after = (await _tool(mcp, "kg_graph_stats"))["strict_type_violations"]
        assert after == before

    asyncio.run(_run())
