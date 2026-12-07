"""Regression tests for v0.3.1-a: error contract and algorithmic hardening."""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Literal

from kg_mcp.ast_sync import sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.limits import MAX_SOURCE_FILE_BYTES
from kg_mcp.models import GraphValidationError
from kg_mcp.server import create_server
from kg_mcp.telemetry import classify_tool_outcome


async def _call(mcp: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    raw = await mcp.call_tool(name, arguments or {})
    return _payload(raw)


def _raw_text(raw: Any) -> str:
    structured = getattr(raw, "structuredContent", None)
    if (
        isinstance(structured, dict)
        and set(structured) == {"result"}
        and isinstance(structured["result"], str)
    ):
        return structured["result"]
    return "\n".join(
        block.text for block in getattr(raw, "content", []) if getattr(block, "type", None) == "text"
    )


def _payload(raw: Any) -> Any:
    structured = getattr(raw, "structuredContent", None)
    if structured is not None:
        if isinstance(structured, dict) and set(structured) == {"result"}:
            value = structured["result"]
        else:
            value = structured
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value
    text = _raw_text(raw)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


# ---------------------------------------------------------------------------
# Verbatim v0.3.0 recursive find_path (src/kg_mcp/engine.py lines 852-1071 at tag v0.3.0),
# kept as the reference implementation for the iterative-DFS equivalence test.
# ---------------------------------------------------------------------------


def _reference_find_path_v030(
    self: LayeredKnowledgeGraph,
    source: str,
    target: str,
    relations: list[str] | None = None,
    exclude_relations: list[str] | None = None,
    direction: Literal["outgoing", "incoming", "both"] = "outgoing",
    max_hops: int = 6,
    max_paths: int = 3,
) -> dict[str, Any]:
    """Find deterministic shortest simple path(s) between source and target up to max_hops."""
    src_id = self.get_node(source).id
    tgt_id = self.get_node(target).id
    if direction not in ("outgoing", "incoming", "both"):
        raise GraphValidationError(
            f"Invalid direction '{direction}'. Must be one of: outgoing, incoming, both."
        )
    if max_hops < 0:
        raise GraphValidationError("max_hops must be >= 0.")
    if max_paths < 1:
        raise GraphValidationError("max_paths must be >= 1.")

    selected_relations = self._resolve_selected_relations(
        relations=relations,
        exclude_relations=exclude_relations,
        strict_exclude=True,
    )

    if src_id == tgt_id:
        return {
            "found": True,
            "source": src_id,
            "target": tgt_id,
            "direction": direction,
            "shortest_hops": 0,
            "paths": [{"length": 0, "nodes": [src_id], "edges": []}],
            "searched_max_hops": max_hops,
            "exhausted": False,
        }

    def _transitions(
        u: str, step_dir: Literal["outgoing", "incoming", "both"] = direction
    ) -> dict[str, list[tuple[str, str, str]]]:
        by_neighbor: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
        for rel in selected_relations:
            if step_dir in ("outgoing", "both"):
                for v in self._outgoing.get(rel, {}).get(u, ()):
                    by_neighbor[v].add((rel, u, v))
            if step_dir in ("incoming", "both"):
                for v in self._incoming.get(rel, {}).get(u, ()):
                    by_neighbor[v].add((rel, v, u))
        return {v: sorted(edges) for v, edges in by_neighbor.items()}

    def _directed_deg(node_id: str, deg_dir: Literal["outgoing", "incoming", "both"]) -> int:
        deg = 0
        for rel in selected_relations:
            if deg_dir in ("outgoing", "both"):
                deg += len(self._outgoing.get(rel, {}).get(node_id, ()))
            if deg_dir in ("incoming", "both"):
                deg += len(self._incoming.get(rel, {}).get(node_id, ()))
        return deg

    def _check_reverse_reachable() -> bool:
        if direction not in ("outgoing", "incoming") or max_hops <= 0 or not selected_relations:
            return False
        rev_dir: Literal["outgoing", "incoming"] = (
            "incoming" if direction == "outgoing" else "outgoing"
        )
        seen: set[str] = {src_id}
        q: deque[tuple[str, int]] = deque([(src_id, 0)])
        while q:
            cur, d = q.popleft()
            if d >= max_hops:
                continue
            for rel in selected_relations:
                nbrs = (
                    self._incoming.get(rel, {}).get(cur, ())
                    if rev_dir == "incoming"
                    else self._outgoing.get(rel, {}).get(cur, ())
                )
                for nxt in nbrs:
                    if nxt == tgt_id:
                        return True
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append((nxt, d + 1))
        return False

    def _unreachable_payload(visited_count: int, exhausted: bool) -> dict[str, Any]:
        src_deg = _directed_deg(src_id, direction)
        tgt_dir: Literal["outgoing", "incoming", "both"] = (
            "incoming"
            if direction == "outgoing"
            else ("outgoing" if direction == "incoming" else "both")
        )
        tgt_deg = _directed_deg(tgt_id, tgt_dir)
        rev_ok = _check_reverse_reachable()
        if exhausted:
            diag = (
                f"Both nodes exist; BFS exhausted {visited_count} reachable nodes (no path)."
            )
        else:
            diag = f"Both nodes exist; no path within max_hops={max_hops} (not exhausted)."
        if rev_ok:
            diag = f"{diag[:-1]}; reverse path exists."
        return {
            "found": False,
            "source": src_id,
            "target": tgt_id,
            "direction": direction,
            "shortest_hops": None,
            "paths": [],
            "searched_max_hops": max_hops,
            "exhausted": exhausted,
            "visited_count": visited_count,
            "source_degree": src_deg,
            "target_degree": tgt_deg,
            "reverse_reachable": rev_ok,
            "diagnostic": diag,
        }

    if not selected_relations:
        return _unreachable_payload(visited_count=1, exhausted=True)

    if max_hops == 0:
        has_unvisited = any(v != src_id for v in _transitions(src_id))
        return _unreachable_payload(visited_count=1, exhausted=not has_unvisited)

    dist: dict[str, int] = {src_id: 0}
    adj_cache: dict[str, dict[str, list[tuple[str, str, str]]]] = {}
    nodes_by_depth: dict[int, list[str]] = defaultdict(list)
    nodes_by_depth[0].append(src_id)
    queue: deque[str] = deque([src_id])
    shortest_hops: int | None = None

    while queue:
        u = queue.popleft()
        d = dist[u]
        if d >= max_hops or (shortest_hops is not None and d >= shortest_hops):
            continue

        trans = _transitions(u)
        adj_cache[u] = trans
        for v in sorted(trans):
            if v not in dist:
                nd = d + 1
                dist[v] = nd
                nodes_by_depth[nd].append(v)
                if v == tgt_id:
                    shortest_hops = nd
                elif nd < max_hops and (shortest_hops is None or nd < shortest_hops):
                    queue.append(v)

    if shortest_hops is None:
        hit_boundary = any(
            any(v not in dist for v in _transitions(u))
            for u in nodes_by_depth.get(max_hops, ())
        )
        return _unreachable_payload(visited_count=len(dist), exhausted=not hit_boundary)

    # Prune backward from target so every DAG branch reaches tgt_id in shortest_hops.
    valid_nodes: set[str] = {tgt_id}
    dag_next: dict[str, list[str]] = {}
    for d in range(shortest_hops - 1, -1, -1):
        for u in nodes_by_depth[d]:
            trans = adj_cache.get(u)
            if trans is None:
                continue
            nexts = sorted(
                v for v in trans if dist.get(v) == d + 1 and v in valid_nodes
            )
            if nexts:
                valid_nodes.add(u)
                dag_next[u] = nexts

    collected: list[dict[str, Any]] = []
    node_stack: list[str] = [src_id]
    edge_stack: list[tuple[str, str, str]] = []

    def _dfs(u: str, depth: int) -> None:
        if len(collected) >= max_paths:
            return
        if depth == shortest_hops:
            collected.append(
                {
                    "length": shortest_hops,
                    "nodes": list(node_stack),
                    "edges": [
                        {"source": e_src, "relation": e_rel, "target": e_tgt}
                        for e_rel, e_src, e_tgt in edge_stack
                    ],
                }
            )
            return

        trans = adj_cache[u]
        for v in dag_next.get(u, ()):
            node_stack.append(v)
            for edge_tuple in trans[v]:
                if len(collected) >= max_paths:
                    break
                edge_stack.append(edge_tuple)
                _dfs(v, depth + 1)
                edge_stack.pop()
            node_stack.pop()
            if len(collected) >= max_paths:
                break

    _dfs(src_id, 0)

    return {
        "found": True,
        "source": src_id,
        "target": tgt_id,
        "direction": direction,
        "shortest_hops": shortest_hops,
        "paths": collected,
        "searched_max_hops": max_hops,
        "exhausted": False,
    }


_REFERENCE_NEEDS = (defaultdict, deque, GraphValidationError, Literal)


# ---------------------------------------------------------------------------
# H3: requirement coverage
# ---------------------------------------------------------------------------


def test_coverage_diamond_ladder_is_linear() -> None:
    graph = LayeredKnowledgeGraph()
    graph.add_node("root", "requirement")
    graph.add_node("impl.py", "file")
    levels = 40
    prev = ["root"]
    for level in range(1, levels + 1):
        cur = [f"L{level}_a", f"L{level}_b"]
        for nid in cur:
            graph.add_node(nid, "requirement")
            for parent in prev:
                graph.add_edge(nid, parent, "part_of")
        prev = cur
    for leaf in prev:
        graph.add_edge("impl.py", leaf, "implements")

    start = time.perf_counter()
    report = graph.trace_requirement_coverage("root")
    elapsed = time.perf_counter() - start

    assert report["total_requirements_in_tree"] == 81
    assert report["coverage_percent"] == 100.0
    assert elapsed < 1.0


def test_coverage_deep_chain_no_recursion_error() -> None:
    graph = LayeredKnowledgeGraph()
    depth = 5000
    for i in range(depth):
        graph.add_node(f"r{i}", "requirement")
    # Add edges deepest-first so each acyclicity check stays O(1).
    for i in range(depth - 1, 0, -1):
        graph.add_edge(f"r{i}", f"r{i - 1}", "part_of")
    graph.add_node("impl.py", "file")
    graph.add_edge("impl.py", f"r{depth - 1}", "implements")

    report = graph.trace_requirement_coverage("r0")
    assert report["total_requirements_in_tree"] == 5000
    assert report["coverage_percent"] == 100.0
    assert report["leaf_requirements"] == [f"r{depth - 1}"]


def test_coverage_output_unchanged_on_existing_shapes() -> None:
    # No shared builder exists in test_engine.py, so the 3-level mixed tree is built inline.
    graph = LayeredKnowledgeGraph()
    for nid in ("Req_Root", "Req_Auth", "Req_Storage", "Req_Auth_JWT"):
        graph.add_node(nid, "requirement", description=f"{nid} desc")
    for nid in ("auth.py", "test_auth.py"):
        graph.add_node(nid, "file")
    graph.add_edge("Req_Auth", "Req_Root", "part_of")
    graph.add_edge("Req_Storage", "Req_Root", "part_of")
    graph.add_edge("Req_Auth_JWT", "Req_Auth", "part_of")
    graph.add_edge("auth.py", "Req_Auth_JWT", "implements")
    graph.add_edge("test_auth.py", "Req_Auth_JWT", "supports")

    report = graph.trace_requirement_coverage("Req_Root")
    assert report == {
        "root_requirement": "Req_Root",
        "require_tests": False,
        "total_requirements_in_tree": 4,
        "leaf_requirements": ["Req_Storage", "Req_Auth_JWT"],
        "covered_requirements": ["Req_Auth_JWT"],
        "uncovered_gaps": ["Req_Storage"],
        "unimplemented_gaps": ["Req_Storage"],
        "untested_gaps": ["Req_Storage"],
        "tombstoned_gaps": [],
        "coverage_percent": 50.0,
        "is_fully_covered": False,
        "requirements": [
            {
                "id": "Req_Root",
                "description": "Req_Root desc",
                "sub_requirements": ["Req_Auth", "Req_Storage"],
                "implemented_by": [],
                "supported_by": [],
                "has_implementation": False,
                "has_tests": False,
                "is_leaf": False,
                "covered": False,
                "tombstoned_implementers": [],
                "tombstoned_supporters": [],
            },
            {
                "id": "Req_Auth",
                "description": "Req_Auth desc",
                "sub_requirements": ["Req_Auth_JWT"],
                "implemented_by": [],
                "supported_by": [],
                "has_implementation": False,
                "has_tests": False,
                "is_leaf": False,
                "covered": True,
                "tombstoned_implementers": [],
                "tombstoned_supporters": [],
            },
            {
                "id": "Req_Storage",
                "description": "Req_Storage desc",
                "sub_requirements": [],
                "implemented_by": [],
                "supported_by": [],
                "has_implementation": False,
                "has_tests": False,
                "is_leaf": True,
                "covered": False,
                "tombstoned_implementers": [],
                "tombstoned_supporters": [],
            },
            {
                "id": "Req_Auth_JWT",
                "description": "Req_Auth_JWT desc",
                "sub_requirements": [],
                "implemented_by": ["auth.py"],
                "supported_by": ["test_auth.py"],
                "has_implementation": True,
                "has_tests": True,
                "is_leaf": True,
                "covered": True,
                "tombstoned_implementers": [],
                "tombstoned_supporters": [],
            },
        ],
    }

    with_tests = graph.trace_requirement_coverage("Req_Root", require_tests=True)
    covered_flags = {item["id"]: item["covered"] for item in with_tests["requirements"]}
    assert covered_flags == {
        "Req_Root": False,
        "Req_Auth": True,
        "Req_Storage": False,
        "Req_Auth_JWT": True,
    }


# ---------------------------------------------------------------------------
# M6: find_path iterative DFS
# ---------------------------------------------------------------------------


def test_find_path_deep_chain_iterative() -> None:
    graph = LayeredKnowledgeGraph()
    n = 3000
    for i in range(n):
        graph.add_node(f"c{i}", "concept")
    for i in range(n - 1):
        graph.add_edge(f"c{i}", f"c{i + 1}", "related_to")

    result = graph.find_path("c0", f"c{n - 1}", max_hops=5000)
    assert result["found"] is True
    assert result["shortest_hops"] == 2999
    assert len(result["paths"][0]["nodes"]) == 3000


def _random_dag(seed: int) -> LayeredKnowledgeGraph:
    rng = random.Random(seed)
    graph = LayeredKnowledgeGraph()
    names = [f"n{i:02d}" for i in range(12)]
    for name in names:
        graph.add_node(name, "component")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            for rel in ("calls", "depends_on"):
                if rng.random() < 0.3:
                    graph.add_edge(names[i], names[j], rel)
    return graph


def test_find_path_iterative_matches_recursive_reference() -> None:
    compared = 0
    found_multi = 0
    for seed in range(50):
        graph = _random_dag(seed)
        rng = random.Random(1000 + seed)
        pairs = [("n00", "n11"), ("n11", "n00")]
        pairs.extend(
            (f"n{rng.randrange(12):02d}", f"n{rng.randrange(12):02d}") for _ in range(2)
        )
        for source, target in pairs:
            for max_paths in (1, 3, 10):
                for direction in ("outgoing", "both"):
                    kwargs: dict[str, Any] = {
                        "source": source,
                        "target": target,
                        "relations": ["calls", "depends_on"],
                        "direction": direction,
                        "max_hops": 6,
                        "max_paths": max_paths,
                    }
                    expected = _reference_find_path_v030(graph, **kwargs)
                    actual = graph.find_path(**kwargs)
                    assert actual == expected, (seed, kwargs)
                    compared += 1
                    if len(actual["paths"]) > 1:
                        found_multi += 1
    assert compared == 50 * 4 * 3 * 2
    assert found_multi > 0  # the fixture really exercises multi-path ordering


# ---------------------------------------------------------------------------
# M6: affinity alpha overflow
# ---------------------------------------------------------------------------


def test_affinity_alpha_overflow_returns_scores() -> None:
    graph = LayeredKnowledgeGraph()
    for nid in ("s", "h", "t", "u"):
        graph.add_node(nid, "component")
    graph.add_edge("s", "h", "calls")
    graph.add_edge("h", "t", "calls")
    graph.add_edge("h", "u", "calls")
    graph.add_edge("u", "t", "depends_on")  # degree(t) = 2 -> 3 ** 1000.0 overflows a float

    md = graph.export_llm_context(
        "s",
        max_hops=2,
        ranking_mode="affinity",
        target_dampening_alpha=1000.0,
    )
    assert "`t`" in md
    assert "`u`" in md


# ---------------------------------------------------------------------------
# M6 / L13: tool-level error contract
# ---------------------------------------------------------------------------


def test_tool_internal_error_is_structured(tmp_path: Path, monkeypatch: Any) -> None:
    async def _run() -> None:
        mcp, ctx = create_server(db_path=tmp_path / "g.json")
        assert (await _call(mcp, "kg_add_node", {"node_id": "a", "node_type": "component"}))["ok"]
        assert (await _call(mcp, "kg_add_node", {"node_id": "b", "node_type": "component"}))["ok"]

        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RecursionError("x")

        monkeypatch.setattr(ctx.graph, "find_path", _boom)
        result = await _call(mcp, "kg_find_path", {"source": "a", "target": "b"})
        assert result["ok"] is False
        assert result["error_type"] == "InternalError"
        assert result["exception_type"] == "RecursionError"
        assert result["error"] == "RecursionError: x"

    asyncio.run(_run())


def test_export_context_error_is_json_string(tmp_path: Path) -> None:
    async def _run() -> None:
        mcp, _ctx = create_server(db_path=tmp_path / "g.json")
        raw = await mcp.call_tool("kg_export_context", {"seed_node_id": "nope"})
        text = _raw_text(raw)
        parsed = json.loads(text)
        assert parsed["ok"] is False
        assert parsed["error_type"] == "NodeNotFoundError"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# M6: per-file scan isolation
# ---------------------------------------------------------------------------


def test_sync_survives_pathological_file(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "gen.py").write_text("x = " + "-" * 200000 + "1\n", encoding="utf-8")
    (repo / "good.py").write_text('"""Good module."""\n', encoding="utf-8")

    graph = LayeredKnowledgeGraph()
    result = sync_python_project(graph, None, repo)
    assert result["ok"] is True
    kinds = [(w["kind"], w.get("file")) for w in result["warnings"]]
    assert ("parse_resource_error", "gen.py") in kinds
    assert graph.get_node("good.py").description == "Good module."


def test_sync_skips_oversized_file(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "big.py").write_bytes(b"#" * (MAX_SOURCE_FILE_BYTES + 1))
    (repo / "small.py").write_text("x = 1\n", encoding="utf-8")

    graph = LayeredKnowledgeGraph()
    result = sync_python_project(graph, None, repo)
    warning = next(w for w in result["warnings"] if w["kind"] == "file_too_large")
    assert warning["file"] == "big.py"
    assert warning["size_bytes"] == MAX_SOURCE_FILE_BYTES + 1
    node_ids = {node.id for node in graph.list_nodes()}
    assert "big.py" not in node_ids
    assert "small.py" in node_ids


# ---------------------------------------------------------------------------
# Telemetry outcome classification
# ---------------------------------------------------------------------------


def test_classify_json_string_error() -> None:
    assert classify_tool_outcome('{"ok":false,"error_type":"X"}') == (False, "X")
    assert classify_tool_outcome('{"ok":false}') == (False, "ToolError")
    assert classify_tool_outcome("# Context Subgraph: a (max_hops=2)\n") == (True, None)
    assert classify_tool_outcome("{not json") == (True, None)
    assert classify_tool_outcome("Error (NodeNotFoundError): legacy") == (False, "NodeNotFoundError")
