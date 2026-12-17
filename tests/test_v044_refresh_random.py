"""v0.4.4-b: random edits against an oracle.

``test_random_edits_equal_a_fresh_build``: small generated projects with import cycles, inheritance
cycles, broken files, moved packages and odd files. After every step the refreshed graph must equal
a fresh build of the files (broken files count with their last good content).

``test_random_edits_with_manual_content``: the same edits on a graph with manual nodes and edges,
hand-written descriptions, tombstones, dormant edges and strict types. The oracle is the AST layer
rebuilt in scan order on top of the same manual content (every AST edge removed, then the normal
sync run), with hand-written descriptions as they were written.

Seeds are fixed. Big runs on real repositories use the same helpers (outside the suite).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.ast_sync import apply_sync_scan, scan_python_project, sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.refresh import GraphRefresher
from kg_mcp.registry import LayerRegistry
from kg_mcp.storage import GraphStorage
from tests._v044_refresh_helpers import (
    Mutator,
    Shadow,
    build_project,
    differences,
    dump_graph,
    object_snapshot,
    objects_unchanged,
    restore_modes,
)

SETTINGS = [
    {"exclude_dirs": [], "include_type_checking": False, "record_cycle_fallbacks": True},
    {"exclude_dirs": [], "include_type_checking": True, "record_cycle_fallbacks": True},
    {"exclude_dirs": ["util"], "include_type_checking": False, "record_cycle_fallbacks": False},
]


def _sync(graph: LayeredKnowledgeGraph, storage: GraphStorage | None, root: Path, cfg: dict[str, Any]) -> None:
    sync_python_project(
        graph,
        storage,
        root,
        prune=True,
        include_type_checking=cfg["include_type_checking"],
        exclude_dirs=set(cfg["exclude_dirs"]) or None,
        record_cycle_fallbacks=cfg["record_cycle_fallbacks"],
    )


def _scan(shadow: Path, cfg: dict[str, Any]) -> Any:
    return scan_python_project(
        shadow, exclude_dirs=set(cfg["exclude_dirs"]) or None, include_type_checking=cfg["include_type_checking"]
    )


def _edges_fn(graph: LayeredKnowledgeGraph) -> Any:
    def edges(kind: str) -> list[tuple[str, str]]:
        if kind == "related":
            return [(e.source, e.target) for e in graph.list_edges() if e.relation == "related_to"]
        return [
            (e.source, e.target)
            for e in graph.list_edges()
            if e.relation == "depends_on" and e.source.endswith(".py") and e.target.endswith(".py")
        ]

    return edges


@pytest.mark.parametrize(
    ("seed", "cfg_index", "history"),
    [(101, 0, False), (103, 2, False), (105, 1, True)],
)
def test_random_edits_equal_a_fresh_build(tmp_path: Path, seed: int, cfg_index: int, history: bool) -> None:
    cfg = SETTINGS[cfg_index]
    rng = random.Random(seed)
    work, shadow_dir = tmp_path / "work", tmp_path / "shadow"
    work.mkdir()
    build_project(work, rng)
    graph = LayeredKnowledgeGraph(strict_types=True)
    storage = GraphStorage(tmp_path / "g.json")
    _sync(graph, storage, work, cfg)
    mutator = Mutator(work, rng, _edges_fn(graph), tmp_path / "outside")
    shadow = Shadow(work, shadow_dir)
    if history:  # a graph made by many small syncs: its cycle choices depend on its history
        for _ in range(6):
            mutator.step(2, ["add_import", "cycle_import", "inherit_cycle", "add_class", "change_base", "remove_import"])
            _sync(graph, storage, work, cfg)
        reloaded = LayeredKnowledgeGraph(strict_types=True)
        storage.load(reloaded)
        graph = reloaded
        mutator.edges_fn = _edges_fn(graph)
    shadow.sync()
    disk = hashlib.md5(storage.path.read_bytes()).hexdigest()
    refresher = GraphRefresher(graph, work)
    assert refresher.prepare(), refresher.describe()
    kept_loaded = refresher.accepted_loaded_resolution and refresher.generation == 0
    loaded = dump_graph(graph)

    try:
        for step in range(32):
            ops = mutator.step(rng.randint(1, 3))
            shadow.sync()
            before, snapshot = dump_graph(graph), object_snapshot(graph)
            refresher.refresh()
            assert refresher.enabled, refresher.describe()
            fresh = LayeredKnowledgeGraph(registry=LayerRegistry(), strict_types=True)
            apply_sync_scan(
                fresh, None, _scan(shadow_dir, cfg), prune=True, dry_run=False,
                record_cycle_fallbacks=cfg["record_cycle_fallbacks"],
            )
            if kept_loaded and refresher.generation == 0:
                assert dump_graph(graph) == loaded, (step, ops)  # nothing real happened: answers kept
            else:
                kept_loaded = False
                assert differences(dump_graph(graph), dump_graph(fresh), before) == [], (step, ops)
            assert objects_unchanged(snapshot) == [], (step, ops)
            generation, revision = refresher.generation, graph.revision
            assert refresher.refresh() is False and refresher.generation == generation and graph.revision == revision
    finally:
        restore_modes(work)
    assert hashlib.md5(storage.path.read_bytes()).hexdigest() == disk  # nothing was written


def _manual_content(graph: LayeredKnowledgeGraph, rng: random.Random, hand: dict[str, str]) -> None:
    files = sorted(n.id for n in graph.list_nodes() if n.type.value == "file" and n.id.endswith(".py"))
    classes = sorted(n.id for n in graph.list_nodes() if n.type.value == "class")
    for i in range(4):
        graph.add_node(f"REQ-{i}", "requirement", f"Requirement {i}")
    for cid in rng.sample(classes, min(6, len(classes))):
        graph.add_edge(cid, f"REQ-{rng.randrange(4)}", "implements")
    for fid in rng.sample(files, min(3, len(files))):
        graph.add_edge(fid, f"REQ-{rng.randrange(4)}", "implements")
    for _ in range(8):  # manual depends_on between AST files, only where they close no cycle
        a, b = rng.sample(files, 2)
        try:
            graph.add_edge(a, b, "depends_on")
        except Exception:  # noqa: BLE001 - cycle or duplicate: skip
            pass
    for a, b in zip(rng.sample(classes, 3), rng.sample(classes, 3), strict=False):
        if a != b:
            graph.add_edge(a, b, "related_to")
    for nid in rng.sample(files + classes, 16):
        hand[nid] = f"HAND-WRITTEN text for {nid}"
        graph.update_node(nid, description=hand[nid])


@pytest.mark.parametrize(("seed", "cfg_index"), [(203, 0), (205, 2)])
def test_random_edits_with_manual_content(tmp_path: Path, seed: int, cfg_index: int) -> None:
    run_manual_content(tmp_path, seed, cfg_index, 32)


def run_manual_content(tmp_path: Path, seed: int, cfg_index: int, steps: int, *, require_cases: bool = True) -> int:
    """The manual-content run of the test above (the big runs call it with more steps)."""
    cfg = SETTINGS[cfg_index]
    rng = random.Random(seed)
    work, shadow_dir = tmp_path / "work", tmp_path / "shadow"
    work.mkdir()
    build_project(work, rng)
    graph = LayeredKnowledgeGraph(strict_types=True)
    storage = GraphStorage(tmp_path / "g.json")
    _sync(graph, storage, work, cfg)
    hand: dict[str, str] = {}
    _manual_content(graph, rng, hand)
    storage.save(graph)
    payload = json.loads(storage.path.read_text(encoding="utf-8"))  # dormant edges: unknown relation
    ids = [n["id"] for n in payload["nodes"] if n["type"] == "file"]
    for a, b in zip(rng.sample(ids, 3), rng.sample(ids, 3), strict=False):
        if a != b:
            payload["edges"].append({"source": a, "target": b, "relation": "future_relation", "metadata": {"note": "x"}})
    storage.path.write_text(json.dumps(payload), encoding="utf-8")
    graph = LayeredKnowledgeGraph(strict_types=True)
    storage.load(graph)
    assert graph.list_dormant_edges() and graph.current_ast_scan() is not None
    mutator = Mutator(work, rng, _edges_fn(graph), tmp_path / "outside")
    shadow = Shadow(work, shadow_dir)
    shadow.sync()
    refresher = GraphRefresher(graph, work)
    assert refresher.prepare(), refresher.describe()
    disk = hashlib.md5(storage.path.read_bytes()).hexdigest()
    implements = [k for k in dump_graph(graph)["edges"] if k.endswith("|implements")]
    seen = {"tombstone": 0, "hand_back": 0, "parked": 0, "returned": 0}
    ever_parked: set[str] = set()

    try:
        for step in range(steps):
            ops = mutator.step(rng.randint(1, 3))
            if step % 7 == 3:  # manual changes between refreshes
                req = f"LATER-{step}"
                graph.add_node(req, "requirement", "added later")
                some = sorted(n.id for n in graph.list_nodes() if n.type.value == "class")
                if some:
                    pick = rng.choice(some)
                    graph.add_edge(pick, req, "implements")
                    hand[pick] = f"HAND-WRITTEN later {step}"
                    graph.update_node(pick, description=hand[pick])
            shadow.sync()
            before = dump_graph(graph)
            prior = graph.clone()
            refresher.refresh()
            assert refresher.enabled, refresher.describe()
            oracle = prior  # same manual content; strip the AST edges and rebuild the layer
            for key in [k for k, e in oracle._edges.items() if e.metadata.get("managed_by") == "ast_sync"]:
                oracle._unlink_edge(*key)
            apply_sync_scan(
                oracle, None, _scan(shadow_dir, cfg), prune=True, dry_run=False,
                record_cycle_fallbacks=cfg["record_cycle_fallbacks"],
            )
            assert differences(dump_graph(graph), dump_graph(oracle), before, hand) == [], (step, ops)
            for key in implements:  # manual edges of a relation the scan never makes are never lost
                assert key in dump_graph(graph)["edges"], key
            assert refresher.refresh() is False
            ever_parked |= set(refresher._parked)
            seen["parked"] = max(seen["parked"], len(refresher._parked))
            seen["returned"] += sum(1 for k in ever_parked if k in graph._nodes and k not in refresher._parked)
            seen["tombstone"] += sum(1 for n in graph.list_nodes() if n.metadata.get("status") == "missing_on_disk")
            seen["hand_back"] += sum(1 for k, v in hand.items() if k in graph._nodes and graph._nodes[k].description == v)
    finally:
        restore_modes(work)
    if require_cases:
        assert seen["tombstone"] and seen["hand_back"] and seen["parked"] and seen["returned"], seen
    assert hashlib.md5(storage.path.read_bytes()).hexdigest() == disk
    assert graph.list_dormant_edges()
    return steps
