"""v0.4.4-a: the build settings (``ast_scan``) stored in the graph file.

Rule under test (ast_sync._settings docs): they are stored only while the AST layer equals the one
scan they describe, and removed as soon as that is not known.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.ast_sync import apply_sync_scan, scan_python_project, sync_python_project
from kg_mcp.ast_sync import main as ast_sync_main
from kg_mcp.engine import LayeredKnowledgeGraph, parse_ast_scan
from kg_mcp.models import PersistenceError
from kg_mcp.registry import LayerRegistry
from kg_mcp.server import create_server
from kg_mcp.storage import GraphStorage

DEFAULT = {"exclude_dirs": [], "include_type_checking": False, "record_cycle_fallbacks": True}


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "a.py").write_text("from pkg import b\n", encoding="utf-8")
    (repo / "pkg" / "b.py").write_text("class B:\n    pass\n", encoding="utf-8")
    return repo


def _stored(storage: GraphStorage) -> Any:
    return json.loads(storage.path.read_text(encoding="utf-8")).get("ast_scan")


def _fresh(tmp_path: Path, **kwargs: Any) -> tuple[LayeredKnowledgeGraph, GraphStorage]:
    return LayeredKnowledgeGraph(strict_types=True, **kwargs), GraphStorage(tmp_path / "g.json")


class _Counts:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.clone = 0
        self.save = 0
        original_clone = LayeredKnowledgeGraph.clone
        original_save = GraphStorage.save

        def clone(graph: LayeredKnowledgeGraph) -> LayeredKnowledgeGraph:
            self.clone += 1
            return original_clone(graph)

        def save(storage: GraphStorage, graph: LayeredKnowledgeGraph) -> Path:
            self.save += 1
            return original_save(storage, graph)

        monkeypatch.setattr(LayeredKnowledgeGraph, "clone", clone)
        monkeypatch.setattr(GraphStorage, "save", save)


def test_cli_stores_the_settings_it_was_given_and_no_path(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "skipme").mkdir()
    (repo / "skipme" / "s.py").write_text("", encoding="utf-8")
    db = tmp_path / "g.json"
    argv = ["--root", str(repo), "--db-path", str(db), "--prune", "--exclude-dir", "skipme"]
    assert ast_sync_main([*argv, "--include-type-checking", "--no-cycle-fallbacks"]) == 0
    text = db.read_text(encoding="utf-8")
    payload = json.loads(text)
    assert payload["ast_scan"] == {
        "exclude_dirs": ["skipme"],
        "include_type_checking": True,
        "record_cycle_fallbacks": False,
    }
    assert list(payload)[:5] == ["schema_version", "saved_at", "active_packs", "strict_types", "ast_scan"]
    assert str(tmp_path) not in text
    assert "skipme/s.py" not in {n["id"] for n in payload["nodes"]}


def test_tool_stores_the_settings_only_for_the_workspace_root(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    mcp, ctx = create_server(db_path=tmp_path / "t.json", workspace_root=repo)

    def call(args: dict[str, Any]) -> Any:
        return asyncio.run(mcp.call_tool("kg_sync_python_ast", args))

    call({"root_dir": ".", "prune": True, "include_type_checking": True, "record_cycle_fallbacks": False})
    assert _stored(ctx.storage) == {
        "exclude_dirs": [],
        "include_type_checking": True,
        "record_cycle_fallbacks": False,
    }
    call({"root_dir": "pkg", "prune": True})  # another folder: the layer is that scan, not the root's
    assert _stored(ctx.storage) is None
    assert ctx.graph.ast_scan is None
    call({"root_dir": str(repo), "prune": True})
    assert _stored(ctx.storage) == DEFAULT


def test_sync_without_prune_stores_when_nothing_is_left_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    graph, storage = _fresh(tmp_path)
    assert sync_python_project(graph, storage, repo)["changed"] is True
    assert _stored(storage) == DEFAULT
    counts = _Counts(monkeypatch)
    revision = graph.revision
    scan = scan_python_project(repo)
    assert apply_sync_scan(graph, storage, scan, prune=True, dry_run=False)["changed"] is False
    assert (counts.clone, counts.save, graph.revision) == (0, 0, revision)


def test_leftovers_remove_the_settings_and_a_pruning_sync_stores_them_again(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    graph, storage = _fresh(tmp_path)
    sync_python_project(graph, storage, repo)
    (repo / "pkg" / "b.py").unlink()
    sync_python_project(graph, storage, repo)  # no prune: pkg/b.py stays in the graph
    assert "pkg/b.py" in {n.id for n in graph.list_nodes()}
    assert _stored(storage) is None and graph.ast_scan is None
    sync_python_project(graph, storage, repo)  # same decision again: no write
    mtime = storage.path.stat().st_mtime_ns
    sync_python_project(graph, storage, repo)
    assert storage.path.stat().st_mtime_ns == mtime
    sync_python_project(graph, storage, repo, prune=True)
    assert _stored(storage) == DEFAULT
    assert "pkg/b.py" not in {n.id for n in graph.list_nodes()}


def test_a_tombstone_that_prune_keeps_is_not_a_leftover(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    graph, storage = _fresh(tmp_path)
    sync_python_project(graph, storage, repo)
    graph.add_node("REQ-1", "requirement", "needs b")
    graph.add_edge("pkg/b.py", "REQ-1", "implements")
    (repo / "pkg" / "b.py").unlink()
    sync_python_project(graph, storage, repo, prune=True)
    assert graph.get_node("pkg/b.py").metadata["status"] == "missing_on_disk"
    assert _stored(storage) == DEFAULT


def test_a_failed_file_whose_nodes_stay_means_not_stored(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    graph, storage = _fresh(tmp_path)
    sync_python_project(graph, storage, repo, prune=True)
    (repo / "pkg" / "b.py").write_text("class B(:\n", encoding="utf-8")
    sync_python_project(graph, storage, repo, prune=True)
    assert "pkg/b.py:B" in {n.id for n in graph.list_nodes()}  # protected, stale
    assert _stored(storage) is None
    # A broken file that has no nodes is just a failure the scan reports: stored.
    (repo / "pkg" / "c.py").write_text("def f(:\n", encoding="utf-8")
    (repo / "pkg" / "b.py").write_text("class B:\n    pass\n", encoding="utf-8")
    sync_python_project(graph, storage, repo, prune=True)
    assert _stored(storage) == DEFAULT


def test_id_type_collision_means_not_stored(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    graph, storage = _fresh(tmp_path)
    graph.add_node("pkg/b.py", "requirement", "manual node with an AST id")
    result = sync_python_project(graph, storage, repo, prune=True)
    assert any(w["kind"] == "id_type_collision" for w in result["warnings"])
    assert _stored(storage) is None


def test_inactive_relation_or_ast_dormant_edge_means_not_stored(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    graph = LayeredKnowledgeGraph(registry=LayerRegistry(enabled_packs=["structural"]), strict_types=True)
    storage = GraphStorage(tmp_path / "g.json")
    result = sync_python_project(graph, storage, repo, prune=True)
    assert any(w["kind"] == "inactive_relation_skipped" for w in result["warnings"])
    assert _stored(storage) is None

    graph = LayeredKnowledgeGraph(strict_types=True)
    storage = GraphStorage(tmp_path / "second.json")
    sync_python_project(graph, storage, repo, prune=True)
    assert _stored(storage) == DEFAULT
    payload = json.loads(storage.path.read_text(encoding="utf-8"))
    payload["edges"].append(
        {
            "source": "pkg/a.py",
            "target": "pkg/b.py",
            "relation": "made_up_relation",
            "metadata": {"managed_by": "ast_sync"},
        }
    )
    storage.path.write_text(json.dumps(payload), encoding="utf-8")
    graph = LayeredKnowledgeGraph(strict_types=True)
    storage.load(graph)
    assert graph.list_dormant_edges()
    sync_python_project(graph, storage, repo, prune=True)
    assert _stored(storage) is None


def test_dry_run_and_hand_made_scans_never_store(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    graph, storage = _fresh(tmp_path)
    sync_python_project(graph, storage, repo, prune=True, dry_run=True)
    assert not storage.path.exists() and graph.ast_scan is None
    scan = scan_python_project(repo)
    scan.settings = None
    apply_sync_scan(graph, storage, scan, prune=True, dry_run=False)
    assert storage.path.exists() and _stored(storage) is None


def test_only_the_settings_changing_is_one_shallow_save_and_changed_stays_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    graph, storage = _fresh(tmp_path)
    sync_python_project(graph, storage, repo, prune=True)
    sync_python_project(graph, storage, repo, prune=True, include_type_checking=True)
    assert _stored(storage) == {**DEFAULT, "include_type_checking": True}

    counts = _Counts(monkeypatch)
    revision = graph.revision
    result = sync_python_project(graph, storage, repo, prune=True)
    assert result["changed"] is False and result["nodes_created"] == 0
    assert (counts.clone, counts.save) == (0, 1)
    assert graph.revision == revision + 1
    assert _stored(storage) == DEFAULT
    sync_python_project(graph, storage, repo, prune=True)
    assert (counts.clone, counts.save) == (0, 1)


def test_a_failing_save_of_the_settings_leaves_the_graph_as_it_was(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    graph, storage = _fresh(tmp_path)
    sync_python_project(graph, storage, repo, prune=True)

    def failing(_storage: GraphStorage, _graph: LayeredKnowledgeGraph) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(GraphStorage, "save", failing)
    revision = graph.revision
    with pytest.raises(OSError):
        sync_python_project(graph, storage, repo, prune=True, include_type_checking=True)
    assert graph.ast_scan == DEFAULT and graph.revision == revision


def test_load_and_save_keep_the_settings_and_malformed_ones_are_absent(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    graph, storage = _fresh(tmp_path)
    sync_python_project(graph, storage, repo, prune=True)
    again = LayeredKnowledgeGraph(strict_types=True)
    assert storage.load(again) and again.ast_scan == DEFAULT
    other = GraphStorage(tmp_path / "copy.json")
    other.save(again)
    assert _stored(other) == DEFAULT

    base = json.loads(storage.path.read_text(encoding="utf-8"))
    for bad in (
        None,
        [],
        "x",
        {},
        {"exclude_dirs": [], "include_type_checking": False},
        {**DEFAULT, "extra": 1},
        {**DEFAULT, "exclude_dirs": "pkg"},
        {**DEFAULT, "exclude_dirs": [1]},
        {**DEFAULT, "include_type_checking": 0},
        {**DEFAULT, "record_cycle_fallbacks": "yes"},
    ):
        assert parse_ast_scan(bad) is None
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({**base, "ast_scan": bad}), encoding="utf-8")
        loaded = LayeredKnowledgeGraph(strict_types=True)
        GraphStorage(path).load(loaded)
        assert loaded.ast_scan is None and len(loaded.list_nodes()) == len(graph.list_nodes())
    assert parse_ast_scan({**DEFAULT, "exclude_dirs": ["b", "a", "a"]})["exclude_dirs"] == ["a", "b"]


def test_clone_staging_and_commit_carry_the_settings(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    graph, storage = _fresh(tmp_path)
    sync_python_project(graph, storage, repo, prune=True)
    for copy in (graph.clone(), graph.clone_shallow()):
        assert copy.ast_scan == DEFAULT and copy.current_ast_scan() == DEFAULT
        copy.ast_scan["exclude_dirs"].append("x")  # a copy owns its settings
        assert graph.ast_scan == DEFAULT
    graph.upsert_batch(nodes=[{"node_id": "REQ-1", "node_type": "requirement", "description": "r"}])
    assert graph.current_ast_scan() == DEFAULT
    staged, _counts = graph.stage_upsert_batch(
        nodes=[{"node_id": "REQ-2", "node_type": "requirement", "description": "r"}]
    )
    graph.commit_staged(staged)
    assert graph.current_ast_scan() == DEFAULT
    storage.save(graph)
    assert _stored(storage) == DEFAULT


def test_manual_writes_keep_them_and_changes_to_the_ast_layer_drop_them(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    mcp, ctx = create_server(db_path=tmp_path / "w.json", workspace_root=repo)

    def call(name: str, args: dict[str, Any]) -> None:
        asyncio.run(mcp.call_tool(name, args))

    call("kg_sync_python_ast", {"root_dir": ".", "prune": True})
    assert _stored(ctx.storage) == DEFAULT
    call("kg_add_node", {"node_id": "REQ-1", "node_type": "requirement", "description": "manual"})
    call("kg_add_edge", {"source": "pkg/b.py", "target": "REQ-1", "relation": "implements"})
    call("kg_update_node", {"node_id": "pkg/b.py", "description": "hand-written text"})
    assert _stored(ctx.storage) == DEFAULT
    assert ctx.graph.get_node("pkg/b.py").description == "hand-written text"
    call("kg_remove_edge", {"source": "pkg/b.py", "target": "REQ-1", "relation": "implements"})
    assert _stored(ctx.storage) == DEFAULT

    call("kg_remove_edge", {"source": "pkg/a.py", "target": "pkg/b.py", "relation": "depends_on"})
    assert _stored(ctx.storage) is None  # an AST edge is gone: the layer is no scan any more
    call("kg_sync_python_ast", {"root_dir": ".", "prune": True})
    assert _stored(ctx.storage) == DEFAULT  # the sync put it back


def test_extra_metadata_on_an_ast_node_means_not_stored(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    graph, storage = _fresh(tmp_path)
    sync_python_project(graph, storage, repo, prune=True)
    graph.update_node("pkg/b.py", metadata={"note": "mine"})
    storage.save(graph)
    assert _stored(storage) is None
    sync_python_project(graph, storage, repo, prune=True)  # sync keeps the extra key
    assert _stored(storage) is None


def test_undo_of_a_failed_manual_write_keeps_the_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    mcp, ctx = create_server(db_path=tmp_path / "u.json", workspace_root=repo)
    asyncio.run(mcp.call_tool("kg_sync_python_ast", {"root_dir": ".", "prune": True}))
    before = ctx.storage.path.read_text(encoding="utf-8")

    def failing(_graph: Any) -> Path:
        raise OSError("boom")

    monkeypatch.setattr(ctx.storage, "save", failing)
    with pytest.raises(PersistenceError):
        ctx.commit_in_place(
            lambda: (
                ctx.graph.add_node("REQ-9", "requirement", "x"),
                lambda: ctx.graph.remove_node("REQ-9"),
            )
        )
    monkeypatch.undo()
    assert "REQ-9" not in {n.id for n in ctx.graph.list_nodes()}
    assert ctx.graph.current_ast_scan() == DEFAULT
    ctx.storage.save(ctx.graph)
    assert _stored(ctx.storage) == DEFAULT
    assert json.loads(before)["ast_scan"] == DEFAULT
