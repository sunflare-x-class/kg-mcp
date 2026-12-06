"""Regression tests for v0.3.1-b: concurrency safety and persist-before-swap commit discipline."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from kg_mcp.ast_sync import apply_sync_scan, scan_python_project, sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import CycleDetectedError, PersistenceError
from kg_mcp.server import create_server
from kg_mcp.storage import GraphStorage


def _payload(raw: Any) -> Any:
    structured = getattr(raw, "structuredContent", None)
    if structured is not None:
        value = structured["result"] if isinstance(structured, dict) and set(structured) == {"result"} else structured
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value
    text = "\n".join(
        block.text for block in getattr(raw, "content", []) if getattr(block, "type", None) == "text"
    )
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


async def _call(mcp: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    return _payload(await mcp.call_tool(name, arguments or {}))


def _disk_edge_keys(db_path: Path) -> set[tuple[str, str, str]]:
    data = json.loads(db_path.read_text(encoding="utf-8"))
    return {(e["source"], e["target"], e["relation"]) for e in data["edges"]}


def _disk_node_ids(db_path: Path) -> set[str]:
    data = json.loads(db_path.read_text(encoding="utf-8"))
    return {n["id"] for n in data["nodes"]}


# ---------------------------------------------------------------------------
# H1: lock-protected check-then-insert
# ---------------------------------------------------------------------------


def test_engine_concurrent_add_edge_never_commits_cycle() -> None:
    previous_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        both_committed = 0
        for _trial in range(300):
            graph = LayeredKnowledgeGraph()
            graph.add_node("A", "component")
            graph.add_node("B", "component")
            barrier = threading.Barrier(2)
            errors: list[BaseException] = []

            def worker(src: str, tgt: str) -> None:
                barrier.wait()
                try:
                    graph.add_edge(src, tgt, "depends_on")
                except CycleDetectedError:
                    pass
                except BaseException as exc:  # pragma: no cover - surfaced below
                    errors.append(exc)

            threads = [
                threading.Thread(target=worker, args=("A", "B")),
                threading.Thread(target=worker, args=("B", "A")),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert errors == []
            keys = {(e.source, e.target) for e in graph.list_edges()}
            if keys == {("A", "B"), ("B", "A")}:
                both_committed += 1
            assert len(keys) == 1
        assert both_committed == 0
    finally:
        sys.setswitchinterval(previous_interval)


def test_tool_concurrent_add_edge_pairs(tmp_path: Path) -> None:
    async def _run() -> None:
        db_path = tmp_path / "pairs.json"
        mcp, _ctx = create_server(db_path=db_path)
        nodes = [{"node_id": f"f{i:02d}.py", "node_type": "file"} for i in range(40)]
        assert (await _call(mcp, "kg_upsert_batch", {"nodes": nodes}))["ok"] is True

        for i in range(20):
            a, b = f"f{2 * i:02d}.py", f"f{2 * i + 1:02d}.py"
            results = await asyncio.gather(
                _call(mcp, "kg_add_edge", {"source": a, "target": b, "relation": "depends_on"}),
                _call(mcp, "kg_add_edge", {"source": b, "target": a, "relation": "depends_on"}),
            )
            oks = [r for r in results if r["ok"] is True]
            errs = [r for r in results if r["ok"] is False]
            assert len(oks) == 1 and len(errs) == 1, results
            assert errs[0]["error_type"] == "CycleDetectedError"

        keys = _disk_edge_keys(db_path)
        assert len(keys) == 20
        for src, tgt, rel in keys:
            assert (tgt, src, rel) not in keys

    asyncio.run(_run())


def test_tool_upsert_races_add_node_without_loss(tmp_path: Path) -> None:
    async def _run() -> None:
        db_path = tmp_path / "race.json"
        mcp, ctx = create_server(db_path=db_path)
        big = [{"node_id": f"src/m{i}.py", "node_type": "file"} for i in range(2000)]
        assert (await _call(mcp, "kg_upsert_batch", {"nodes": big}))["ok"] is True

        results = await asyncio.gather(
            _call(mcp, "kg_upsert_batch", {"nodes": [{"node_id": "BATCH", "node_type": "component"}]}),
            *[
                _call(mcp, "kg_add_node", {"node_id": f"RACE{i}", "node_type": "component"})
                for i in range(30)
            ],
        )
        assert all(r["ok"] is True for r in results), [r for r in results if not r["ok"]]

        expected = {"BATCH", *(f"RACE{i}" for i in range(30))}
        in_memory = {node.id for node in ctx.graph.list_nodes()}
        assert expected <= in_memory
        assert expected <= _disk_node_ids(db_path)
        assert len(in_memory) == 2031

    asyncio.run(_run())


def test_clone_under_concurrent_mutation_no_runtime_error() -> None:
    graph = LayeredKnowledgeGraph()
    errors: list[BaseException] = []

    def mutator(worker: int) -> None:
        try:
            for i in range(200):
                graph.add_node(f"w{worker}_{i}", "component")
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=mutator, args=(w,)) for w in range(4)]
    for t in threads:
        t.start()
    clones = 0
    for _ in range(200):
        clone = graph.clone()
        assert clone.lock is not graph.lock
        clones += 1
    for t in threads:
        t.join()
    assert errors == []
    assert clones == 200
    assert len(graph.list_nodes()) == 800


# ---------------------------------------------------------------------------
# M5: persist failure rolls back
# ---------------------------------------------------------------------------


def _seed_server(db_path: Path, workspace_root: Path | None = None) -> tuple[Any, Any]:
    mcp, ctx = create_server(db_path=db_path, workspace_root=workspace_root)
    ctx.graph.upsert_batch(
        nodes=[
            {"node_id": "a", "node_type": "component", "description": "A"},
            {"node_id": "b", "node_type": "component", "description": "B"},
            {"node_id": "c", "node_type": "component", "description": "C"},
        ],
        edges=[
            {"source": "a", "target": "b", "relation": "depends_on"},
            {"source": "b", "target": "c", "relation": "calls"},
        ],
    )
    ctx.storage.save(ctx.graph)
    return mcp, ctx


def _node_dump(graph: LayeredKnowledgeGraph, node_id: str) -> Any:
    try:
        return graph.get_node_details(node_id, include_edges="full")
    except Exception:
        return None


def _edges_dump(graph: LayeredKnowledgeGraph) -> list[dict[str, Any]]:
    return [e.model_dump(mode="json") for e in graph.list_edges()]


_SINGLE_OPS: dict[str, tuple[str, dict[str, Any], str]] = {
    "add_node": ("kg_add_node", {"node_id": "n_new", "node_type": "component"}, "n_new"),
    "add_edge": ("kg_add_edge", {"source": "a", "target": "c", "relation": "depends_on"}, "a"),
    "remove_edge": ("kg_remove_edge", {"source": "a", "target": "b", "relation": "depends_on"}, "a"),
    "remove_node": ("kg_remove_node", {"node_id": "b"}, "b"),
    "update_node": (
        "kg_update_node",
        {"node_id": "a", "description": "changed", "metadata": {"k": 1}},
        "a",
    ),
}


@pytest.mark.parametrize("op", list(_SINGLE_OPS))
def test_persist_failure_rolls_back_each_single_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    tool, args, target = _SINGLE_OPS[op]

    async def _run() -> None:
        db_path = tmp_path / "g.json"
        mcp, ctx = _seed_server(db_path)
        graph = ctx.graph
        disk_before = db_path.read_text(encoding="utf-8")
        stats_before = graph.graph_stats()
        edges_before = _edges_dump(graph)
        node_before = _node_dump(graph, target)
        revision_before = graph.revision

        def failing_save(_graph: Any) -> Path:
            raise OSError("disk full")

        monkeypatch.setattr(ctx.storage, "save", failing_save)
        result = await _call(mcp, tool, args)
        assert result["ok"] is False
        assert result["error_type"] == "PersistenceError"
        assert result["rolled_back"] is True
        assert result["persisted"] is False
        assert result["path"] == str(db_path)

        assert graph.graph_stats() == stats_before
        assert _edges_dump(graph) == edges_before
        assert _node_dump(graph, target) == node_before
        assert graph.revision == revision_before
        assert db_path.read_text(encoding="utf-8") == disk_before

        monkeypatch.undo()
        retry = await _call(mcp, tool, args)
        assert retry["ok"] is True, retry
        disk = json.loads(db_path.read_text(encoding="utf-8"))
        assert disk["nodes"] == [n.model_dump(mode="json") for n in graph.list_nodes()]
        assert disk["edges"] == _edges_dump(graph)
        assert disk_before != db_path.read_text(encoding="utf-8")

    asyncio.run(_run())


def test_persist_failure_upsert_batch_leaves_graph_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _run() -> None:
        db_path = tmp_path / "g.json"
        mcp, ctx = _seed_server(db_path)
        graph = ctx.graph
        stats_before = graph.graph_stats()
        edges_before = _edges_dump(graph)
        revision_before = graph.revision

        def failing_save(_graph: Any) -> Path:
            raise OSError("disk full")

        monkeypatch.setattr(ctx.storage, "save", failing_save)
        batch = {
            "nodes": [{"node_id": "x", "node_type": "component"}],
            "edges": [{"source": "x", "target": "a", "relation": "calls"}],
        }
        result = await _call(mcp, "kg_upsert_batch", batch)
        assert result["error_type"] == "PersistenceError"
        assert result["rolled_back"] is True
        assert graph.graph_stats() == stats_before
        assert _edges_dump(graph) == edges_before
        assert graph.revision == revision_before

        monkeypatch.undo()
        assert (await _call(mcp, "kg_upsert_batch", batch))["ok"] is True
        assert "x" in _disk_node_ids(db_path)

    asyncio.run(_run())


def test_persist_failure_sync_leaves_graph_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "a.py").write_text("class Foo:\n    pass\n", encoding="utf-8")

    db_path = tmp_path / "g.json"
    mcp, ctx = _seed_server(db_path, workspace_root=tmp_path)
    graph = ctx.graph
    stats_before = graph.graph_stats()
    revision_before = graph.revision
    disk_before = db_path.read_text(encoding="utf-8")

    def failing_save(_graph: Any) -> Path:
        raise OSError("disk full")

    async def _run() -> None:
        monkeypatch.setattr(ctx.storage, "save", failing_save)
        result = await _call(mcp, "kg_sync_python_ast", {"root_dir": "repo"})
        assert result["ok"] is False
        assert result["error_type"] == "PersistenceError"
        assert result["rolled_back"] is True
        assert graph.graph_stats() == stats_before
        assert graph.revision == revision_before
        assert db_path.read_text(encoding="utf-8") == disk_before

        monkeypatch.undo()
        retry = await _call(mcp, "kg_sync_python_ast", {"root_dir": "repo"})
        assert retry["ok"] is True
        assert retry["changed"] is True
        assert "pkg/a.py:Foo" in _disk_node_ids(db_path)

    asyncio.run(_run())

    # The library-level entry point behaves the same with a failing commit callback.
    before = graph.graph_stats()

    def failing_commit(_staged: LayeredKnowledgeGraph) -> None:
        raise PersistenceError(str(db_path), OSError("disk full"))

    (repo / "pkg" / "b.py").write_text("class Bar:\n    pass\n", encoding="utf-8")
    scan = scan_python_project(repo)
    with pytest.raises(PersistenceError):
        apply_sync_scan(graph, ctx.storage, scan, prune=False, dry_run=False, commit=failing_commit)
    assert graph.graph_stats() == before


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="read-only directory semantics do not apply to root",
)
def test_readonly_dir_live_add_node_is_consistent(tmp_path: Path) -> None:
    db_dir = tmp_path / "ro"
    db_dir.mkdir()
    db_path = db_dir / "graph.json"

    async def _run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "kg_mcp.server", "--db-path", str(db_path)],
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                os.chmod(db_dir, 0o555)
                try:
                    added = _payload(
                        await session.call_tool(
                            "kg_add_node", {"node_id": "UNPERSISTED", "node_type": "component"}
                        )
                    )
                    assert added["ok"] is False
                    assert added["error_type"] == "PersistenceError"
                    assert added["rolled_back"] is True

                    fetched = _payload(
                        await session.call_tool("kg_get_node", {"node_id": "UNPERSISTED"})
                    )
                    assert fetched["ok"] is False
                    assert fetched["error_type"] == "NodeNotFoundError"
                finally:
                    os.chmod(db_dir, 0o755)

                retried = _payload(
                    await session.call_tool(
                        "kg_add_node", {"node_id": "UNPERSISTED", "node_type": "component"}
                    )
                )
                assert retried["ok"] is True

    try:
        asyncio.run(_run())
    finally:
        os.chmod(db_dir, 0o755)
    assert "UNPERSISTED" in _disk_node_ids(db_path)


def test_warm_noop_sync_still_zero_clone_zero_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "a.py").write_text("from pkg import b\n", encoding="utf-8")
    (repo / "pkg" / "b.py").write_text("class B:\n    pass\n", encoding="utf-8")

    graph = LayeredKnowledgeGraph(strict_types=True)
    storage = GraphStorage(tmp_path / "g.json")
    first = sync_python_project(graph, storage, repo)
    assert first["changed"] is True

    counters = {"clone": 0, "save": 0}
    original_clone = LayeredKnowledgeGraph.clone
    original_save = GraphStorage.save

    def counting_clone(self: LayeredKnowledgeGraph) -> LayeredKnowledgeGraph:
        counters["clone"] += 1
        return original_clone(self)

    def counting_save(self: GraphStorage, g: LayeredKnowledgeGraph) -> Path:
        counters["save"] += 1
        return original_save(self, g)

    monkeypatch.setattr(LayeredKnowledgeGraph, "clone", counting_clone)
    monkeypatch.setattr(GraphStorage, "save", counting_save)

    revision_before = graph.revision
    scan = scan_python_project(repo)
    second = apply_sync_scan(graph, storage, scan, prune=True, dry_run=False)
    assert second["changed"] is False
    assert counters == {"clone": 0, "save": 0}
    assert graph.revision == revision_before
