"""Regression tests for v0.3.1-d: AST-sync ownership, tombstones, relinking, and confinement."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.ast_sync import scan_python_project, sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.server import create_server
from kg_mcp.storage import GraphStorage


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel_path, content in files.items():
        full = root / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")


def _payload(raw: Any) -> Any:
    structured = getattr(raw, "structuredContent", None)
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


class _Counters:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.clone = 0
        self.save = 0
        original_clone = LayeredKnowledgeGraph.clone
        original_save = GraphStorage.save

        def counting_clone(graph: LayeredKnowledgeGraph) -> LayeredKnowledgeGraph:
            self.clone += 1
            return original_clone(graph)

        def counting_save(storage: GraphStorage, graph: LayeredKnowledgeGraph) -> Path:
            self.save += 1
            return original_save(storage, graph)

        monkeypatch.setattr(LayeredKnowledgeGraph, "clone", counting_clone)
        monkeypatch.setattr(GraphStorage, "save", counting_save)

    def reset(self) -> None:
        self.clone = 0
        self.save = 0


# ---------------------------------------------------------------------------
# R5 fixture: pkg/a.py with class Foo, both implementing REQ-1, then a.py renamed
# ---------------------------------------------------------------------------

_A_SOURCE = '"""Module A docstring."""\nclass Foo:\n    """Foo docstring."""\n'


def _r5_setup(tmp_path: Path) -> tuple[Path, LayeredKnowledgeGraph, GraphStorage]:
    repo = tmp_path / "repo"
    _write_files(repo, {"pkg/__init__.py": "", "pkg/a.py": _A_SOURCE})
    storage = GraphStorage(tmp_path / "graph.json")
    graph = LayeredKnowledgeGraph(strict_types=True)
    sync_python_project(graph, storage, repo)
    graph.add_node("REQ-1", "requirement", description="Requirement one")
    graph.add_edge("pkg/a.py", "REQ-1", "implements")
    graph.add_edge("pkg/a.py:Foo", "REQ-1", "implements")
    storage.save(graph)
    assert graph.trace_requirement_coverage("REQ-1")["coverage_percent"] == 100.0

    (repo / "pkg" / "a.py").rename(repo / "pkg" / "a_renamed.py")
    return repo, graph, storage


def test_prune_tombstones_node_with_manual_edges(tmp_path: Path) -> None:
    repo, graph, storage = _r5_setup(tmp_path)
    result = sync_python_project(graph, storage, repo, prune=True)

    assert result["changed"] is True
    assert result["nodes_tombstoned"] == 2
    for nid in ("pkg/a.py", "pkg/a.py:Foo"):
        assert graph.get_node(nid).metadata["status"] == "missing_on_disk"
    implements = {(e.source, e.target) for e in graph.list_edges() if e.relation == "implements"}
    assert implements == {("pkg/a.py", "REQ-1"), ("pkg/a.py:Foo", "REQ-1")}

    at_risk = result["semantic_edges_at_risk"]
    assert [entry["node_id"] for entry in at_risk] == ["pkg/a.py", "pkg/a.py:Foo"]
    assert all(entry["action"] == "tombstoned" for entry in at_risk)
    assert at_risk[0]["node_type"] == "file"
    assert at_risk[0]["edges"] == [
        {"source": "pkg/a.py", "relation": "implements", "target": "REQ-1"}
    ]

    tomb_warnings = [w for w in result["warnings"] if w["kind"] == "tombstoned_missing_on_disk"]
    assert len(tomb_warnings) == 2
    assert all(w["semantic_edge_count"] == 1 for w in tomb_warnings)

    part_of = {(e.source, e.target) for e in graph.list_edges() if e.relation == "part_of"}
    assert ("pkg/a.py", "pkg") not in part_of
    assert ("pkg/a.py:Foo", "pkg/a.py") not in part_of
    assert ("pkg/a_renamed.py", "pkg") in part_of
    assert graph.graph_stats()["tombstoned_nodes"] == ["pkg/a.py", "pkg/a.py:Foo"]


def test_prune_dry_run_reports_would_tombstone_without_mutation(tmp_path: Path) -> None:
    repo, graph, storage = _r5_setup(tmp_path)
    disk_before = storage.path.read_text(encoding="utf-8")
    revision_before = graph.revision

    result = sync_python_project(graph, storage, repo, prune=True, dry_run=True)
    assert result["dry_run"] is True
    assert result["nodes_tombstoned"] == 2
    assert {entry["action"] for entry in result["semantic_edges_at_risk"]} == {"would_tombstone"}
    assert graph.revision == revision_before
    assert "status" not in graph.get_node("pkg/a.py").metadata
    assert storage.path.read_text(encoding="utf-8") == disk_before


def test_tombstone_coverage_reports_tombstoned_gaps(tmp_path: Path) -> None:
    repo, graph, storage = _r5_setup(tmp_path)
    sync_python_project(graph, storage, repo, prune=True)

    cov = graph.trace_requirement_coverage("REQ-1")
    assert cov["coverage_percent"] == 0.0
    assert cov["tombstoned_gaps"] == ["REQ-1"]
    entry = cov["requirements"][0]
    assert entry["implemented_by"] == []
    assert entry["has_implementation"] is False
    assert entry["tombstoned_implementers"] == ["pkg/a.py", "pkg/a.py:Foo"]
    assert entry["tombstoned_supporters"] == []


def test_tombstone_still_missing_is_noop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, graph, storage = _r5_setup(tmp_path)
    sync_python_project(graph, storage, repo, prune=True)

    counters = _Counters(monkeypatch)
    revision_before = graph.revision
    result = sync_python_project(graph, storage, repo, prune=True)
    assert result["changed"] is False
    assert counters.clone == 0
    assert counters.save == 0
    assert graph.revision == revision_before
    assert result["nodes_tombstoned"] == 0
    assert {entry["action"] for entry in result["semantic_edges_at_risk"]} == {"still_missing"}
    assert not [w for w in result["warnings"] if w["kind"] == "tombstoned_missing_on_disk"]


def test_tombstone_revives_when_file_returns(tmp_path: Path) -> None:
    repo, graph, storage = _r5_setup(tmp_path)
    sync_python_project(graph, storage, repo, prune=True)
    graph.update_node("pkg/a.py", description="Curated description")

    (repo / "pkg" / "a.py").write_text(_A_SOURCE, encoding="utf-8")
    result = sync_python_project(graph, storage, repo, prune=True)
    assert result["nodes_revived"] >= 1
    assert result["changed"] is True
    for nid in ("pkg/a.py", "pkg/a.py:Foo"):
        node = graph.get_node(nid)
        assert "status" not in node.metadata
        assert node.metadata["managed_by"] == "ast_sync"
    assert graph.get_node("pkg/a.py").description == "Curated description"
    assert graph.get_node("pkg/a.py:Foo").description == "Foo docstring."
    assert graph.trace_requirement_coverage("REQ-1")["coverage_percent"] == 100.0
    assert "tombstoned_nodes" not in graph.graph_stats()


# ---------------------------------------------------------------------------
# kg_relink_node
# ---------------------------------------------------------------------------


def test_relink_node_moves_semantic_edges_and_retires_old(tmp_path: Path) -> None:
    repo, graph, storage = _r5_setup(tmp_path)
    mcp, ctx = create_server(db_path=storage.path, strict_types=True, workspace_root=tmp_path)
    synced = _call(mcp, "kg_sync_python_ast", {"root_dir": "repo", "prune": True})
    assert synced["nodes_tombstoned"] == 2

    moved = _call(
        mcp, "kg_relink_node", {"old_node_id": "pkg/a.py", "new_node_id": "pkg/a_renamed.py"}
    )
    assert moved["ok"] is True
    assert moved["edges_moved"] == 1
    assert moved["old_removed"] is True
    moved_cls = _call(
        mcp,
        "kg_relink_node",
        {"old_node_id": "pkg/a.py:Foo", "new_node_id": "pkg/a_renamed.py:Foo"},
    )
    assert moved_cls["edges_moved"] == 1

    cov = _call(mcp, "kg_trace_requirement_coverage", {"requirement_id": "REQ-1"})
    assert cov["coverage_percent"] == 100.0
    assert cov["requirements"][0]["implemented_by"] == ["pkg/a_renamed.py", "pkg/a_renamed.py:Foo"]
    saved = json.loads(storage.path.read_text(encoding="utf-8"))
    assert "pkg/a.py" not in {n["id"] for n in saved["nodes"]}
    assert ctx.graph.graph_stats().get("tombstoned_nodes") is None


def _relink_server(tmp_path: Path) -> tuple[Any, Any]:
    mcp, ctx = create_server(db_path=tmp_path / "relink.json", workspace_root=tmp_path)
    ctx.graph.upsert_batch(
        nodes=[
            {"node_id": "old.py", "node_type": "file"},
            {"node_id": "new.py", "node_type": "file"},
            {"node_id": "x.py", "node_type": "file"},
        ]
    )
    return mcp, ctx


def test_relink_node_cycle_aborts_atomically(tmp_path: Path) -> None:
    mcp, ctx = _relink_server(tmp_path)
    ctx.graph.add_edge("x.py", "new.py", "depends_on")
    ctx.graph.add_edge("old.py", "x.py", "depends_on")
    ctx.storage.save(ctx.graph)
    edges_before = [e.model_dump() for e in ctx.graph.list_edges()]
    revision_before = ctx.graph.revision
    disk_before = ctx.storage.path.read_text(encoding="utf-8")

    result = _call(mcp, "kg_relink_node", {"old_node_id": "old.py", "new_node_id": "new.py"})
    assert result["ok"] is False
    assert result["error_type"] == "CycleDetectedError"
    assert result["cycle_path"] == ["new.py", "x.py", "new.py"]
    assert [e.model_dump() for e in ctx.graph.list_edges()] == edges_before
    assert ctx.graph.revision == revision_before
    assert ctx.graph.get_node("old.py").id == "old.py"
    assert ctx.storage.path.read_text(encoding="utf-8") == disk_before


def test_relink_node_self_loop_skipped(tmp_path: Path) -> None:
    mcp, ctx = _relink_server(tmp_path)
    ctx.graph.add_edge("new.py", "old.py", "depends_on")
    ctx.graph.add_edge("old.py", "x.py", "calls")

    result = _call(mcp, "kg_relink_node", {"old_node_id": "old.py", "new_node_id": "new.py"})
    assert result["ok"] is True
    assert result["edges_moved"] == 1
    assert result["edges_skipped"] == [
        {"source": "new.py", "relation": "depends_on", "target": "old.py", "reason": "self_loop"}
    ]
    keys = {(e.source, e.target, e.relation) for e in ctx.graph.list_edges()}
    assert keys == {("new.py", "x.py", "calls")}


def test_relink_node_rejects_same_id(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write_files(repo, {"pkg/__init__.py": "", "pkg/a.py": _A_SOURCE})
    mcp, ctx = create_server(db_path=tmp_path / "g.json", workspace_root=tmp_path)
    assert _call(mcp, "kg_sync_python_ast", {"root_dir": "repo"})["ok"] is True
    revision_before = ctx.graph.revision
    disk_before = ctx.storage.path.read_text(encoding="utf-8")

    for old in ("pkg/a.py", "./pkg/a.py"):
        result = _call(mcp, "kg_relink_node", {"old_node_id": old, "new_node_id": "pkg/a.py"})
        assert result["ok"] is False
        assert result["error_type"] == "GraphValidationError"
        assert "same node" in result["error"]
    assert ctx.graph.revision == revision_before
    assert ctx.storage.path.read_text(encoding="utf-8") == disk_before


def test_relink_node_remove_old_false_moves_not_copies(tmp_path: Path) -> None:
    mcp, ctx = create_server(db_path=tmp_path / "g.json", workspace_root=tmp_path)
    ctx.graph.upsert_batch(
        nodes=[
            {"node_id": "pkg", "node_type": "module"},
            {"node_id": "pkg/old.py", "node_type": "file"},
            {"node_id": "pkg/new.py", "node_type": "file"},
            {"node_id": "tests/test_old.py", "node_type": "file"},
            {"node_id": "REQ-1", "node_type": "requirement"},
        ],
        edges=[
            {"source": "pkg/old.py", "target": "REQ-1", "relation": "implements"},
            {"source": "tests/test_old.py", "target": "pkg/old.py", "relation": "supports"},
            {
                "source": "pkg/old.py",
                "target": "pkg",
                "relation": "part_of",
                "metadata": {"managed_by": "ast_sync"},
            },
        ],
    )

    result = _call(
        mcp,
        "kg_relink_node",
        {"old_node_id": "pkg/old.py", "new_node_id": "pkg/new.py", "remove_old": False},
    )
    assert result["ok"] is True
    assert result["edges_moved"] == 2
    assert result["old_removed"] is False

    old = _call(mcp, "kg_get_node", {"node_id": "pkg/old.py", "include_edges": "full"})
    assert old["outgoing"] == {"part_of": [{"target": "pkg", "metadata": {"managed_by": "ast_sync"}}]}
    assert old["incoming"] == {}
    new = _call(mcp, "kg_get_node", {"node_id": "pkg/new.py", "include_edges": "full"})
    assert [e["target"] for e in new["outgoing"]["implements"]] == ["REQ-1"]
    assert [e["source"] for e in new["incoming"]["supports"]] == ["tests/test_old.py"]


def _dormant_db(tmp_path: Path, *, with_existing_new_edge: bool) -> Path:
    db = tmp_path / "dormant.json"
    graph = LayeredKnowledgeGraph()
    for nid in ("old.py", "new.py", "lib.py"):
        graph.add_node(nid, "file")
    graph.add_edge("old.py", "lib.py", "depends_on", metadata={"note": "from old", "k": "old"})
    if with_existing_new_edge:
        graph.add_edge("new.py", "lib.py", "depends_on", metadata={"k": "new"})
    GraphStorage(db).save(graph)
    return db


def test_relink_node_moves_dormant_semantic_edges_under_pack_subset(tmp_path: Path) -> None:
    db = _dormant_db(tmp_path, with_existing_new_edge=False)
    mcp, ctx = create_server(db_path=db, layers=["structural", "reasoning"], workspace_root=tmp_path)
    result = _call(mcp, "kg_relink_node", {"old_node_id": "old.py", "new_node_id": "new.py"})
    assert result["ok"] is True, result
    assert result["dormant_edges_moved"] == 1
    assert result["edges_moved"] == 1
    assert ctx.graph.graph_stats()["dormant_edges_by_relation"] == {"depends_on": 1}

    reloaded = LayeredKnowledgeGraph()
    GraphStorage(db).load(reloaded)
    edges = {(e.source, e.target, e.relation): e.metadata for e in reloaded.list_edges()}
    assert edges == {("new.py", "lib.py", "depends_on"): {"note": "from old", "k": "old"}}
    assert "old.py" not in {n.id for n in reloaded.list_nodes()}

    # Second case: a dormant new -> lib edge already exists; metadata merges, existing wins.
    other = tmp_path / "second"
    other.mkdir()
    db2 = _dormant_db(other, with_existing_new_edge=True)
    mcp2, _ctx2 = create_server(
        db_path=db2, layers=["structural", "reasoning"], workspace_root=tmp_path
    )
    merged = _call(mcp2, "kg_relink_node", {"old_node_id": "old.py", "new_node_id": "new.py"})
    assert merged["ok"] is True
    assert merged["edges_merged"] == 1
    assert merged["edges_moved"] == 0
    reloaded2 = LayeredKnowledgeGraph()
    GraphStorage(db2).load(reloaded2)
    edges2 = {(e.source, e.target, e.relation): e.metadata for e in reloaded2.list_edges()}
    assert edges2 == {("new.py", "lib.py", "depends_on"): {"note": "from old", "k": "new"}}


# ---------------------------------------------------------------------------
# Protection of unparsable files, ID/type collisions, manual nodes
# ---------------------------------------------------------------------------


def test_prune_protects_files_that_fail_to_parse(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write_files(repo, {"pkg/__init__.py": "", "pkg/a.py": _A_SOURCE})
    storage = GraphStorage(tmp_path / "g.json")
    graph = LayeredKnowledgeGraph(strict_types=True)
    sync_python_project(graph, storage, repo)
    edges_before = {(e.source, e.target, e.relation) for e in graph.list_edges()}

    (repo / "pkg" / "a.py").write_text("def broken(:\n", encoding="utf-8")
    result = sync_python_project(graph, storage, repo, prune=True)
    assert any(w["kind"] == "syntax_error" and w["file"] == "pkg/a.py" for w in result["warnings"])
    assert result["nodes_pruned"] == 0
    assert result["nodes_tombstoned"] == 0
    for nid in ("pkg/a.py", "pkg/a.py:Foo"):
        assert "status" not in graph.get_node(nid).metadata
    edges_after = {(e.source, e.target, e.relation) for e in graph.list_edges()}
    assert ("pkg/a.py", "pkg", "part_of") in edges_after
    assert ("pkg/a.py:Foo", "pkg/a.py", "part_of") in edges_after
    assert edges_after == edges_before


def test_id_type_collision_converges_and_does_not_adopt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _write_files(repo, {"pkg/__init__.py": ""})
    storage = GraphStorage(tmp_path / "g.json")
    graph = LayeredKnowledgeGraph(strict_types=True)
    graph.add_node("pkg", "component", description="Manual component")
    storage.save(graph)

    counters = _Counters(monkeypatch)
    first = sync_python_project(graph, storage, repo)
    assert first["changed"] is True
    assert first["nodes_created"] == 1  # pkg/__init__.py only
    for run in (2, 3):
        counters.reset()
        result = sync_python_project(graph, storage, repo)
        assert result["changed"] is False, run
        assert counters.clone == 0 and counters.save == 0
        collisions = [w for w in result["warnings"] if w["kind"] == "id_type_collision"]
        assert len(collisions) == 1
        assert collisions[0]["node_id"] == "pkg"
        assert collisions[0]["existing_type"] == "component"
        assert collisions[0]["ast_type"] == "module"
        assert collisions[0]["managed_by"] is None
    assert any(w["kind"] == "id_type_collision" for w in first["warnings"])

    pkg = graph.get_node("pkg")
    assert pkg.type.value == "component"
    assert pkg.metadata == {}
    assert ("pkg/__init__.py", "pkg", "part_of") not in {
        (e.source, e.target, e.relation) for e in graph.list_edges()
    }


def test_same_type_manual_node_not_adopted(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write_files(repo, {"src/m.py": '"""M module."""\n', "src/other.py": "x = 1\n"})
    storage = GraphStorage(tmp_path / "g.json")
    graph = LayeredKnowledgeGraph(strict_types=True)
    graph.add_node("src/m.py", "file", metadata={"owner": "me"})

    sync_python_project(graph, storage, repo)
    assert graph.get_node("src/m.py").metadata == {"owner": "me"}
    assert graph.get_node("src/m.py").description == "M module."

    (repo / "src" / "m.py").unlink()
    result = sync_python_project(graph, storage, repo, prune=True)
    node = graph.get_node("src/m.py")
    assert node.metadata == {"owner": "me"}
    assert result["nodes_tombstoned"] == 0


# ---------------------------------------------------------------------------
# Workspace confinement (M10)
# ---------------------------------------------------------------------------


def _workspace(tmp_path: Path) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    other = tmp_path / "other"
    _write_files(ws, {"a.py": '"""In workspace."""\n'})
    _write_files(other, {"b.py": '"""Outside workspace."""\n'})
    return ws, other


def test_workspace_rejects_outside_root(tmp_path: Path) -> None:
    ws, other = _workspace(tmp_path)
    mcp, _ctx = create_server(db_path=tmp_path / "g.json", workspace_root=ws)
    result = _call(mcp, "kg_sync_python_ast", {"root_dir": str(other)})
    assert result["ok"] is False
    assert result["error_type"] == "WorkspaceViolationError"


def test_workspace_rejects_dotdot_traversal(tmp_path: Path) -> None:
    ws, _other = _workspace(tmp_path)
    mcp, _ctx = create_server(db_path=tmp_path / "g.json", workspace_root=ws)
    result = _call(mcp, "kg_sync_python_ast", {"root_dir": "../other"})
    assert result["error_type"] == "WorkspaceViolationError"


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unsupported")
def test_workspace_rejects_symlinked_dir_escape(tmp_path: Path) -> None:
    ws, other = _workspace(tmp_path)
    (ws / "link").symlink_to(other, target_is_directory=True)
    mcp, _ctx = create_server(db_path=tmp_path / "g.json", workspace_root=ws)
    result = _call(mcp, "kg_sync_python_ast", {"root_dir": "link"})
    assert result["error_type"] == "WorkspaceViolationError"


def test_workspace_relative_root_resolves_against_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, _other = _workspace(tmp_path)
    mcp, ctx = create_server(db_path=tmp_path / "g.json", workspace_root=ws)
    monkeypatch.chdir(tmp_path)
    result = _call(mcp, "kg_sync_python_ast", {"root_dir": "."})
    assert result["ok"] is True
    assert result["files_scanned"] == 1
    node_ids = {n.id for n in ctx.graph.list_nodes()}
    assert node_ids == {"a.py"}


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unsupported")
def test_symlinked_file_outside_root_skipped(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    _write_files(repo, {"real.py": '"""Real."""\n'})
    _write_files(outside, {"secret.py": '"""SECRET_TOKEN=abc123 (outside repo)"""\n'})
    (repo / "link.py").symlink_to(outside / "secret.py")

    storage = GraphStorage(tmp_path / "g.json")
    graph = LayeredKnowledgeGraph()
    result = sync_python_project(graph, storage, repo)
    assert "link.py" not in {n.id for n in graph.list_nodes()}
    assert any(
        w["kind"] == "symlink_outside_root" and w["file"] == "link.py" for w in result["warnings"]
    )
    assert "SECRET_TOKEN" not in storage.path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Exclude lists (L17)
# ---------------------------------------------------------------------------


def test_exclude_build_only_at_top_level(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "src/pkg/__init__.py": "",
            "src/pkg/build/x.py": "X = 1\n",
            "build/lib/y.py": "Y = 1\n",
            "dist/z.py": "Z = 1\n",
        },
    )
    scanned = {n["node_id"] for n in scan_python_project(tmp_path).nodes}
    assert "src/pkg/build/x.py" in scanned
    assert "build/lib/y.py" not in scanned
    assert "dist/z.py" not in scanned


def test_exclude_tox_and_caches(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "keep.py": "K = 1\n",
            ".tox/py/a.py": "A = 1\n",
            ".mypy_cache/b.py": "B = 1\n",
            ".nox/c.py": "C = 1\n",
            "lib/site-packages/d.py": "D = 1\n",
        },
    )
    scan = scan_python_project(tmp_path)
    assert scan.files_scanned == 1
    assert {n["node_id"] for n in scan.nodes} == {"keep.py"}

