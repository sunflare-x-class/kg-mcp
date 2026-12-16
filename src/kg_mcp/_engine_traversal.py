"""Traversal over the graph: BFS lineage, topological order, cycle-fallback analysis and path search (read-only)."""

from __future__ import annotations

import heapq
import json
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any, Literal

from kg_mcp import _engine_text
from kg_mcp.models import (
    CycleDetectedError,
    GraphValidationError,
    RelationNotFoundError,
    TopologicalDirection,
)
from kg_mcp.registry import relation_suggestion

if TYPE_CHECKING:
    from kg_mcp.engine import LayeredKnowledgeGraph


class _UnionAdjacency(Mapping[str, "frozenset[str] | set[str]"]):
    """Read-only adjacency view merging a relation layer with its cycle-fallback edges."""

    __slots__ = ("_base", "_extra")

    def __init__(self, base: Mapping[str, set[str]], extra: Mapping[str, set[str]]) -> None:
        self._base = base
        self._extra = extra

    def __getitem__(self, key: str) -> frozenset[str] | set[str]:
        base = self._base.get(key)
        extra = self._extra.get(key)
        if not extra:
            if base is None:
                raise KeyError(key)
            return base
        if not base:
            return extra
        return base | extra

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        try:
            return self[key]
        except KeyError:
            return default

    def __iter__(self) -> Iterator[str]:
        yield from self._base
        for key in self._extra:
            if key not in self._base:
                yield key

    def __len__(self) -> int:
        return len(self._base) + sum(1 for key in self._extra if key not in self._base)


def bfs_layer(graph: LayeredKnowledgeGraph, start: str, adjacency: dict[str, set[str]]) -> list[str]:
    """Traverse a single-layer adjacency map deterministically without revisiting nodes."""
    return list(bfs_depths(start, adjacency))


def bfs_depths(start: str, adjacency: Mapping[str, set[str]]) -> dict[str, int]:
    """BFS from start: {node: shortest hop count}, in deterministic BFS order (start excluded)."""
    depths: dict[str, int] = {}
    visited: set[str] = {start}
    queue: deque[tuple[str, int]] = deque([(start, 0)])
    while queue:
        current, depth = queue.popleft()
        for neighbor in sorted(adjacency.get(current, ())):
            if neighbor not in visited:
                visited.add(neighbor)
                depths[neighbor] = depth + 1
                queue.append((neighbor, depth + 1))
    return depths


def topological_sort(
    graph: LayeredKnowledgeGraph,
    relation: str,
    subset_nodes: list[str] | None = None,
) -> list[str]:
    """Run Kahn's algorithm with deterministic lexicographical tie-breaking, optionally scoped."""
    spec = graph.registry.get_relation(relation)
    if not spec.acyclic:
        raise GraphValidationError(
            f"Topological sort is only defined for acyclic relations; '{relation}' is cyclic."
        )

    subset_ids: set[str] | None = None
    if subset_nodes is not None:
        subset_ids = {graph.get_node(nid).id for nid in subset_nodes}
        if not subset_ids:
            return []

    out_map = graph._outgoing.get(relation, {})
    in_map = graph._incoming.get(relation, {})

    active_nodes: set[str] = set(out_map.keys()) | set(in_map.keys())
    for targets in out_map.values():
        active_nodes.update(targets)

    if not active_nodes:
        return sorted(subset_ids) if subset_ids is not None else []

    # Build directed edges in output order: u -> v means u must appear before v.
    forward_adj: dict[str, list[str]] = {nid: [] for nid in active_nodes}
    in_degree: dict[str, int] = {nid: 0 for nid in active_nodes}

    for src, targets in out_map.items():
        for tgt in sorted(targets):
            if spec.topological_direction == TopologicalDirection.SOURCE_FIRST:
                u, v = src, tgt
            else:
                u, v = tgt, src
            forward_adj[u].append(v)
            in_degree[v] += 1

    heap: list[str] = [nid for nid, deg in in_degree.items() if deg == 0]
    heapq.heapify(heap)

    ordered: list[str] = []
    while heap:
        current = heapq.heappop(heap)
        ordered.append(current)
        for nxt in sorted(forward_adj[current]):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                heapq.heappush(heap, nxt)

    if len(ordered) != len(active_nodes):
        raise CycleDetectedError(
            relation=relation,
            cycle_path=[],
            message=f"Topological sort failed: cycle detected in relation '{relation}'.",
        )

    if subset_ids is None:
        return ordered

    scoped = [nid for nid in ordered if nid in subset_ids]
    missing_isolated = sorted(subset_ids - set(scoped))
    return [*scoped, *missing_isolated]


def get_cycle_fallback_analysis(
    graph: LayeredKnowledgeGraph,
    relation: str,
    subset_nodes: list[str] | None = None,
) -> dict[str, Any]:
    """Detect strongly connected cycles combining ``relation`` and its ``cycle_fallback`` edges."""
    spec = graph.registry.get_relation(relation)
    subset_ids: set[str] | None = None
    if subset_nodes is not None:
        subset_ids = {graph.get_node(nid).id for nid in subset_nodes}
        if not subset_ids:
            return {"cycle_fallback_edges": [], "cycle_groups": []}

    if not graph.registry.is_relation_active("related_to"):
        return {"cycle_fallback_edges": [], "cycle_groups": []}

    fallback_pairs: list[tuple[str, str]] = []
    for src, targets in graph._outgoing.get("related_to", {}).items():
        for tgt in targets:
            edge = graph._edges[(src, tgt, "related_to")]
            if (
                edge.metadata.get("reason") == "cycle_fallback"
                and edge.metadata.get("original_relation") == spec.name
            ):
                fallback_pairs.append((src, tgt))

    if not fallback_pairs:
        return {"cycle_fallback_edges": [], "cycle_groups": []}

    adj_sets: dict[str, set[str]] = defaultdict(set)
    for src, targets in graph._outgoing.get(spec.name, {}).items():
        if targets:
            adj_sets[src].update(targets)
    for src, tgt in fallback_pairs:
        adj_sets[src].add(tgt)

    all_nodes = sorted(set(adj_sets.keys()) | {t for tgts in adj_sets.values() for t in tgts})
    adj = {u: sorted(tgts) for u, tgts in adj_sets.items()}

    # Iterative Tarjan's SCC over the combined graph (RecursionError-proof on deep graphs).
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []

    for start in all_nodes:
        if start in indices:
            continue
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)
        call_stack: list[list[Any]] = [[start, 0]]

        while call_stack:
            frame = call_stack[-1]
            v: str = frame[0]
            idx: int = frame[1]
            nbrs = adj.get(v, ())
            if idx < len(nbrs):
                frame[1] = idx + 1
                w = nbrs[idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append([w, 0])
                elif w in on_stack and indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) >= 2 or (len(comp) == 1 and v in adj_sets.get(v, ())):
                        comp.sort()
                        sccs.append(comp)
                if call_stack:
                    parent: str = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]

    sccs.sort(key=lambda comp: (comp[0], len(comp)))
    if subset_ids is not None:
        matched_sccs = [
            comp
            for comp in sccs
            if (len(comp) >= 2 and len(set(comp) & subset_ids) >= 2)
            or (len(comp) == 1 and comp[0] in subset_ids)
        ]
    else:
        matched_sccs = sccs

    node_to_scc_idx = {nid: idx for idx, comp in enumerate(matched_sccs) for nid in comp}
    matched_fb_edges: list[dict[str, str]] = []
    fallback_scc_indices: set[int] = set()
    for src, tgt in sorted(fallback_pairs):
        scc_idx = node_to_scc_idx.get(src)
        if scc_idx is not None and scc_idx == node_to_scc_idx.get(tgt):
            fallback_scc_indices.add(scc_idx)
            matched_fb_edges.append(
                {"source": src, "target": tgt, "original_relation": spec.name}
            )
    cycle_groups = [
        comp for idx, comp in enumerate(matched_sccs) if idx in fallback_scc_indices
    ]
    return {
        "cycle_fallback_edges": matched_fb_edges,
        "cycle_groups": cycle_groups,
    }


def get_lineage(
    graph: LayeredKnowledgeGraph,
    node_id: str,
    relation: str,
    kind: Literal["ancestors", "descendants"],
    include_cycle_fallback: bool = True,
) -> dict[str, Any]:
    """BFS ancestors (incoming) or descendants (outgoing) of node_id within relation.

    Returns ``{"nodes": [...]}`` (all hops, BFS order) plus, when non-empty, ``direct`` (the
    depth-1 nodes), ``max_depth`` (the deepest shortest-hop distance) and
    ``via_cycle_fallback`` (nodes reachable only through a cycle_fallback edge); for an empty
    result whose node has edges of the same relation in the opposite direction, a direction
    ``hint``.
    """
    if kind not in ("ancestors", "descendants"):
        raise GraphValidationError(f"Invalid lineage kind '{kind}'.")
    resolved_id = graph.get_node(node_id).id
    spec = graph.registry.get_relation(relation)
    direction: Literal["out", "in"] = "in" if kind == "ancestors" else "out"
    use_fb = graph._fallback_enabled(include_cycle_fallback, [spec.name])
    adjacency = graph._adjacency(spec.name, direction, use_fb)
    depths = bfs_depths(resolved_id, adjacency)
    nodes = list(depths)
    result: dict[str, Any] = {"nodes": nodes}
    if nodes:
        result["direct"] = [nid for nid in nodes if depths[nid] == 1]
        result["max_depth"] = max(depths.values())
    if isinstance(adjacency, _UnionAdjacency) and nodes:
        strict = set(bfs_layer(graph, resolved_id, graph._adjacency(spec.name, direction, False)))  # type: ignore[arg-type]
        via = [nid for nid in nodes if nid not in strict]
        if via:
            result["via_cycle_fallback"] = via
    if not nodes:
        other: Literal["out", "in"] = "out" if direction == "in" else "in"
        opposite = len(graph._adjacency(spec.name, other, use_fb).get(resolved_id, ()))
        if opposite:
            _new_tool_map = {
                ("depends_on", "in"): "kg_importers",
                ("depends_on", "out"): "kg_imports",
                ("inherits_from", "in"): "kg_subclasses",
                ("inherits_from", "out"): "kg_bases",
            }
            suggested = _new_tool_map.get(
                (spec.name, other),
                "kg_analyze_blast_radius" if other == "in" else "kg_get_node",
            )
            result["next_call"] = {
                "tool": suggested,
                "args": {"node_id": resolved_id},
            }
    return result


def get_lineage_by_depth(
    graph: LayeredKnowledgeGraph,
    node_id: str,
    relation: str,
    kind: Literal["ancestors", "descendants"],
    include_cycle_fallback: bool = True,
    *,
    within: str | None = None,
) -> dict[str, Any]:
    """Compute direct and per-depth lineage for the intent-named lineage tools.

    ``within`` filters *after* the traversal: paths through nodes outside the prefix are
    followed, only nodes under it are returned, and depth keys stay true hop distances (so
    they may have gaps). ``node_id`` itself may lie outside the prefix. Contrast with
    ``analyze_blast_radius(id_prefix=...)``, which never leaves the prefix.
    ``total_unscoped`` is the count before filtering.
    """
    if kind not in ("ancestors", "descendants"):
        raise GraphValidationError(f"Invalid lineage kind '{kind}'.")
    norm_within = (
        _engine_text.normalize_prefix(within, "within") if within is not None else None
    )
    resolved_id = graph.get_node(node_id).id
    spec = graph.registry.get_relation(relation)
    direction: Literal["out", "in"] = "in" if kind == "ancestors" else "out"
    use_fb = graph._fallback_enabled(include_cycle_fallback, [spec.name])
    adjacency = graph._adjacency(spec.name, direction, use_fb)
    depths = bfs_depths(resolved_id, adjacency)

    by_depth: dict[str, list[str]] = {}
    for nid, depth in depths.items():
        by_depth.setdefault(str(depth), []).append(nid)
    direct = list(by_depth.get("1", ()))

    via_cycle_fallback: list[str] = []
    direct_via_cycle_fallback: list[str] = []
    if isinstance(adjacency, _UnionAdjacency) and depths:
        strict = set(
            bfs_layer(graph, resolved_id, graph._adjacency(spec.name, direction, False))
        )
        via_cycle_fallback = [nid for nid in depths if nid not in strict]
        for nid in direct:
            src, tgt = (nid, resolved_id) if direction == "in" else (resolved_id, nid)
            if graph._is_fallback_only(src, tgt, spec.name):
                direct_via_cycle_fallback.append(nid)

    total_unscoped = len(depths)
    if norm_within is not None:
        direct = [nid for nid in direct if nid.startswith(norm_within)]
        via_cycle_fallback = [n for n in via_cycle_fallback if n.startswith(norm_within)]
        direct_via_cycle_fallback = [
            n for n in direct_via_cycle_fallback if n.startswith(norm_within)
        ]
        scoped = {
            depth: [nid for nid in ids if nid.startswith(norm_within)]
            for depth, ids in by_depth.items()
        }
        by_depth = {depth: ids for depth, ids in scoped.items() if ids}

    return {
        "node_id": resolved_id,
        "direct": direct,
        "by_depth": by_depth,
        "total_all_depths": sum(len(ids) for ids in by_depth.values()),
        "total_unscoped": total_unscoped,
        "via_cycle_fallback": via_cycle_fallback,
        "direct_via_cycle_fallback": direct_via_cycle_fallback,
    }


def resolve_selected_relations(
    graph: LayeredKnowledgeGraph,
    relations: list[str] | None,
    exclude_relations: list[str] | None,
    *,
    strict_exclude: bool = False,
) -> list[str]:
    if relations is None:
        selected = [spec.name for spec in graph.registry.active_relations()]
    else:
        selected = [graph.registry.get_relation(rel).name for rel in relations]

    if exclude_relations:
        excluded_set: set[str] = set()
        for rel in exclude_relations:
            if strict_exclude:
                excluded_set.add(graph.registry.get_relation(rel).name)
            else:
                if not graph.registry.is_known_relation(rel):
                    active_names = [spec.name for spec in graph.registry.active_relations()]
                    raise RelationNotFoundError(
                        f"Unknown relation '{rel}' in exclude_relations. Active relations: "
                        f"[{', '.join(active_names)}]."
                        f"{relation_suggestion(rel, active_names)}"
                    )
                excluded_set.add(rel)
        selected = [rel for rel in selected if rel not in excluded_set]

    return list(dict.fromkeys(selected))


def find_path(
    graph: LayeredKnowledgeGraph,
    source: str,
    target: str,
    relations: list[str] | None = None,
    exclude_relations: list[str] | None = None,
    direction: Literal["outgoing", "incoming", "both"] = "outgoing",
    max_hops: int = 6,
    max_paths: int = 3,
    include_cycle_fallback: bool = True,
) -> dict[str, Any]:
    """Find deterministic shortest simple path(s) between source and target up to max_hops.

    With ``include_cycle_fallback`` (default) and ``related_to`` not selected, paths may use
    the cycle_fallback edges of selected acyclic relations; such path edges carry
    ``cycle_fallback: true`` and ``cycle_fallback_edges_used`` counts them.
    """
    src_id = graph.get_node(source).id
    tgt_id = graph.get_node(target).id
    if direction not in ("outgoing", "incoming", "both"):
        raise GraphValidationError(
            f"Invalid direction '{direction}'. Must be one of: outgoing, incoming, both."
        )
    if max_hops < 0:
        raise GraphValidationError("max_hops must be >= 0.")
    if max_paths < 1:
        raise GraphValidationError("max_paths must be >= 1.")

    selected_relations = resolve_selected_relations(
        graph,
        relations=relations,
        exclude_relations=exclude_relations,
        strict_exclude=True,
    )
    use_fb = graph._fallback_enabled(include_cycle_fallback, selected_relations)

    def _nbrs(rel: str, node: str, step: Literal["out", "in"]) -> Any:
        return graph._adjacency(rel, step, use_fb).get(node, ())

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
                for v in _nbrs(rel, u, "out"):
                    by_neighbor[v].add((rel, u, v))
            if step_dir in ("incoming", "both"):
                for v in _nbrs(rel, u, "in"):
                    by_neighbor[v].add((rel, v, u))
        return {v: sorted(edges) for v, edges in by_neighbor.items()}

    def _directed_deg(node_id: str, deg_dir: Literal["outgoing", "incoming", "both"]) -> int:
        deg = 0
        for rel in selected_relations:
            if deg_dir in ("outgoing", "both"):
                deg += len(_nbrs(rel, node_id, "out"))
            if deg_dir in ("incoming", "both"):
                deg += len(_nbrs(rel, node_id, "in"))
        return deg

    def _check_reverse_reachable() -> tuple[bool, set[str]]:
        if direction not in ("outgoing", "incoming") or max_hops <= 0 or not selected_relations:
            return False, {src_id}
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
                nbrs = _nbrs(rel, cur, "in" if rev_dir == "incoming" else "out")
                for nxt in nbrs:
                    if nxt == tgt_id:
                        seen.add(nxt)
                        return True, seen
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append((nxt, d + 1))
        return False, seen

    def _unreachable_payload(visited_nodes: set[str], exhausted: bool) -> dict[str, Any]:
        visited_count = len(visited_nodes)
        src_deg = _directed_deg(src_id, direction)
        tgt_dir: Literal["outgoing", "incoming", "both"] = (
            "incoming"
            if direction == "outgoing"
            else ("outgoing" if direction == "incoming" else "both")
        )
        tgt_deg = _directed_deg(tgt_id, tgt_dir)
        rev_ok, rev_visited = _check_reverse_reachable()
        if exhausted:
            diag = (
                f"Both nodes exist; BFS exhausted {visited_count} reachable nodes (no path)."
            )
        else:
            diag = f"Both nodes exist; no path within max_hops={max_hops} (not exhausted)."
        if rev_ok:
            diag = f"{diag[:-1]}; reverse path exists."

        visited_scope = visited_nodes | rev_visited
        selected_set = set(selected_relations)
        fallback_in_scope = 0
        fallback_rels: set[str] = set()
        if (
            not use_fb
            and "related_to" not in selected_set
            and selected_set
            and graph.registry.is_relation_active("related_to")
        ):
            for fb_src, targets in graph._outgoing.get("related_to", {}).items():
                for fb_tgt in targets:
                    if fb_src not in visited_scope and fb_tgt not in visited_scope:
                        continue
                    edge = graph._edges[(fb_src, fb_tgt, "related_to")]
                    if edge.metadata.get("reason") != "cycle_fallback":
                        continue
                    orig_rel = edge.metadata.get("original_relation")
                    if orig_rel in selected_set:
                        fallback_in_scope += 1
                        fallback_rels.add(orig_rel)

        if fallback_in_scope > 0:
            diag = (
                f"{diag} Note: {', '.join(sorted(fallback_rels))} is acyclic and "
                f"{fallback_in_scope} cycle-closing edge(s) in scope are stored on "
                f"related_to (reason='cycle_fallback'); retry with "
                f"relations={json.dumps([*selected_relations, 'related_to'])}."
            )

        payload: dict[str, Any] = {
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
        if fallback_in_scope > 0:
            payload["cycle_fallback_edges_in_scope"] = fallback_in_scope
        return payload

    if not selected_relations:
        return _unreachable_payload(visited_nodes={src_id}, exhausted=True)

    if max_hops == 0:
        has_unvisited = any(v != src_id for v in _transitions(src_id))
        return _unreachable_payload(visited_nodes={src_id}, exhausted=not has_unvisited)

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
        return _unreachable_payload(visited_nodes=set(dist.keys()), exhausted=not hit_boundary)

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
    fallback_used: set[tuple[str, str, str]] = set()
    node_stack: list[str] = [src_id]
    edge_stack: list[tuple[str, str, str]] = []

    def _flat_pairs(u: str) -> list[tuple[str, tuple[str, str, str]]]:
        trans_u = adj_cache.get(u, {})
        return [(v, e) for v in dag_next.get(u, ()) for e in trans_u[v]]

    # Iterative DFS over the shortest-path DAG; emits paths in exactly the order of
    # the former recursive implementation (dag_next order, then sorted edge tuples).
    frames: list[tuple[str, int, list[tuple[str, tuple[str, str, str]]], int]] = [
        (src_id, 0, _flat_pairs(src_id), 0)
    ]
    while frames and len(collected) < max_paths:
        u, depth, pairs, i = frames[-1]
        if i >= len(pairs):
            frames.pop()
            if frames:
                node_stack.pop()
                edge_stack.pop()
            continue
        frames[-1] = (u, depth, pairs, i + 1)
        v, edge_tuple = pairs[i]
        node_stack.append(v)
        edge_stack.append(edge_tuple)
        if depth + 1 == shortest_hops:
            path_edges: list[dict[str, Any]] = []
            for e_rel, e_src, e_tgt in edge_stack:
                entry: dict[str, Any] = {"source": e_src, "relation": e_rel, "target": e_tgt}
                if use_fb and graph._is_fallback_only(e_src, e_tgt, e_rel):
                    entry["cycle_fallback"] = True
                    fallback_used.add((e_src, e_tgt, e_rel))
                path_edges.append(entry)
            collected.append(
                {
                    "length": shortest_hops,
                    "nodes": list(node_stack),
                    "edges": path_edges,
                }
            )
            node_stack.pop()
            edge_stack.pop()
        else:
            frames.append((v, depth + 1, _flat_pairs(v), 0))

    found_payload: dict[str, Any] = {
        "found": True,
        "source": src_id,
        "target": tgt_id,
        "direction": direction,
        "shortest_hops": shortest_hops,
        "paths": collected,
        "searched_max_hops": max_hops,
        "exhausted": False,
    }
    if fallback_used:
        found_payload["cycle_fallback_edges_used"] = len(fallback_used)
    return found_payload
