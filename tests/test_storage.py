"""Tests for atomic JSON persistence and snapshotting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import GraphValidationError
from kg_mcp.registry import LayerRegistry
from kg_mcp.storage import GraphStorage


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
