"""Reports built over the graph: requirement coverage tracing and blast-radius analysis (read-only)."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import TYPE_CHECKING, Any

from kg_mcp import _engine_text
from kg_mcp.limits import DESC_PREVIEW_CHARS
from kg_mcp.models import GraphValidationError, NodeType, is_tombstone

if TYPE_CHECKING:
    from kg_mcp.engine import LayeredKnowledgeGraph


def analyze_blast_radius(
    graph: LayeredKnowledgeGraph,
    node_id: str,
    compact: bool = True,
    *,
    relations: list[str] | None = None,
    id_prefix: str | None = None,
    max_hops: int | None = None,
    include_cycle_fallback: bool = True,
    rollups: bool = False,
    summary_only: bool = False,
) -> dict[str, Any]:
    """Find all nodes impacted if node_id changes, optionally scoped by relations, id_prefix, and max_hops.

    With ``include_cycle_fallback`` (default) and ``related_to`` not selected, hop distances
    also follow the cycle_fallback edges of the selected acyclic relations
    (``cycle_fallback_edges_used`` counts the ones traversed).

    ``rollups`` appends ``counts_by_hop`` and ``counts_by_package`` when more than
    ``ROLLUP_MIN_ITEMS`` nodes are affected. ``summary_only`` always appends them and omits
    every node list.
    """
    resolved_id = graph.get_node(node_id).id
    if relations is None:
        active_impact = [
            rel for rel in graph.IMPACT_RELATIONS if graph.registry.is_relation_active(rel)
        ]
    else:
        if not relations:
            raise GraphValidationError("relations cannot be empty when specified.")
        active_impact = list(
            dict.fromkeys(graph.registry.get_relation(rel).name for rel in relations)
        )

    norm_id_prefix = (
        _engine_text.normalize_prefix(id_prefix, "id_prefix") if id_prefix is not None else None
    )
    if max_hops is not None and (
        isinstance(max_hops, bool) or not isinstance(max_hops, int) or max_hops < 1
    ):
        raise GraphValidationError("max_hops must be an integer >= 1 when specified.")

    use_fb = graph._fallback_enabled(include_cycle_fallback, active_impact)
    incoming = {rel: graph._adjacency(rel, "in", use_fb) for rel in active_impact}
    fallback_used: set[tuple[str, str, str]] = set()
    distances: dict[str, int] = {resolved_id: 0}
    via_edges: dict[str, list[dict[str, str]]] = defaultdict(list)
    counts_by_relation: dict[str, int] = {rel: 0 for rel in active_impact}
    queue: deque[str] = deque([resolved_id])

    while queue:
        current = queue.popleft()
        if max_hops is not None and distances[current] >= max_hops:
            continue
        next_hop = distances[current] + 1
        for rel in active_impact:
            for caller in sorted(incoming[rel].get(current, ())):
                if caller == resolved_id:
                    continue
                if norm_id_prefix is not None and not caller.startswith(norm_id_prefix):
                    continue
                if use_fb and graph._is_fallback_only(caller, current, rel):
                    fallback_used.add((caller, current, rel))
                via_edges[caller].append({"relation": rel, "via": current})
                counts_by_relation[rel] += 1
                if caller not in distances:
                    distances[caller] = next_hop
                    queue.append(caller)

    max_hops_reached = False
    if max_hops is not None:
        for current, hop in distances.items():
            if hop != max_hops:
                continue
            for rel in active_impact:
                for caller in incoming[rel].get(current, ()):
                    if caller == resolved_id:
                        continue
                    if norm_id_prefix is not None and not caller.startswith(norm_id_prefix):
                        continue
                    if caller not in distances:
                        max_hops_reached = True
                        break
                if max_hops_reached:
                    break
            if max_hops_reached:
                break

    affected_ids = sorted(
        (nid for nid in distances if nid != resolved_id),
        key=lambda nid: (distances[nid], nid),
    )

    result: dict[str, Any] = {
        "target_node": resolved_id,
        "active_impact_relations": active_impact,
        "total_affected": len(affected_ids),
        "direct_impacts": [nid for nid in affected_ids if distances[nid] == 1],
        "transitive_impacts": [nid for nid in affected_ids if distances[nid] >= 2],
        "counts_by_relation": counts_by_relation,
    }
    if fallback_used:
        result["cycle_fallback_edges_used"] = len(fallback_used)
    if norm_id_prefix is not None:
        result["id_prefix"] = norm_id_prefix
    if max_hops is not None:
        result["max_hops"] = max_hops
        result["max_hops_reached"] = max_hops_reached
    if summary_only:
        del result["direct_impacts"], result["transitive_impacts"]
    elif compact:
        affected_by_hop: dict[str, list[dict[str, Any]]] = {}
        for nid in affected_ids:
            hop_key = str(distances[nid])
            affected_by_hop.setdefault(hop_key, []).append(
                {
                    "id": nid,
                    "type": graph._nodes[nid].type.value,
                    "relations": sorted({item["relation"] for item in via_edges[nid]}),
                }
            )
        result["affected_by_hop"] = affected_by_hop
    else:
        result["affected_nodes"] = [
            {
                "id": nid,
                "type": graph._nodes[nid].type.value,
                "description": _engine_text.md_single_line(
                    graph._nodes[nid].description, DESC_PREVIEW_CHARS
                ),
                "hop": distances[nid],
                "via": sorted(
                    via_edges[nid], key=lambda item: (item["relation"], item["via"])
                ),
            }
            for nid in affected_ids
        ]
    if summary_only or (rollups and len(affected_ids) > graph.ROLLUP_MIN_ITEMS):
        counts_by_hop: dict[str, int] = {}
        for nid in affected_ids:
            hop_key = str(distances[nid])
            counts_by_hop[hop_key] = counts_by_hop.get(hop_key, 0) + 1
        result["counts_by_hop"] = counts_by_hop
        result["counts_by_package"] = graph.package_rollup(affected_ids, norm_id_prefix)
    return result


def trace_requirement_coverage(
    graph: LayeredKnowledgeGraph,
    requirement_id: str,
    require_tests: bool = False,
) -> dict[str, Any]:
    """Trace sub-requirements (part_of) and implementations (implements), flagging gaps."""
    root = graph.get_node(requirement_id)
    graph.registry.get_relation("part_of")
    graph.registry.get_relation("implements")
    if require_tests:
        graph.registry.get_relation("supports")
        supports_active = True
    else:
        supports_active = graph.registry.is_relation_active("supports")

    part_of_in = graph._incoming.get("part_of", {})
    implements_in = graph._incoming.get("implements", {})
    supports_in = graph._incoming.get("supports", {}) if supports_active else {}

    # Discover requirement hierarchy starting from root via incoming part_of edges.
    tree_ids: list[str] = [root.id]
    children_map: dict[str, list[str]] = defaultdict(list)
    visited: set[str] = {root.id}
    queue: deque[str] = deque([root.id])

    while queue:
        current = queue.popleft()
        child_reqs = [
            nid
            for nid in sorted(part_of_in.get(current, ()))
            if graph._nodes[nid].type == NodeType.REQUIREMENT
        ]
        children_map[current] = child_reqs
        for child_id in child_reqs:
            if child_id not in visited:
                visited.add(child_id)
                tree_ids.append(child_id)
                queue.append(child_id)

    def _split_sources(sources: Any) -> tuple[list[str], list[str]]:
        live: list[str] = []
        tombstoned: list[str] = []
        for src in sorted(sources):
            if is_tombstone(graph._nodes[src]):
                tombstoned.append(src)
            else:
                live.append(src)
        return live, tombstoned

    impl_split: dict[str, tuple[list[str], list[str]]] = {
        req_id: _split_sources(implements_in.get(req_id, ())) for req_id in tree_ids
    }
    supp_split: dict[str, tuple[list[str], list[str]]] = {
        req_id: _split_sources(supports_in.get(req_id, ())) for req_id in tree_ids
    }

    def _is_directly_covered(req_id: str) -> bool:
        # Tombstoned (missing-on-disk) sources never count as coverage.
        has_impl = bool(impl_split[req_id][0])
        if not require_tests:
            return has_impl
        has_tests = bool(supp_split[req_id][0])
        return has_impl and has_tests

    def _would_be_covered_with_tombstones(req_id: str) -> bool:
        live_impl, tomb_impl = impl_split[req_id]
        has_impl = bool(live_impl or tomb_impl)
        if not require_tests:
            return has_impl
        live_supp, tomb_supp = supp_split[req_id]
        return has_impl and bool(live_supp or tomb_supp)

    def _compute_coverage(
        tree_ids: list[str],
        children_map: dict[str, list[str]],
        is_direct: Any,
    ) -> dict[str, bool]:
        """Iterative post-order coverage over the requirement DAG in O(V + E)."""
        covered: dict[str, bool] = {}
        state: dict[str, int] = {}  # 0/absent=new, 1=on stack, 2=done
        for start in tree_ids:
            if state.get(start) == 2:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]  # (node, next-child-index)
            state[start] = 1
            while stack:
                node, idx = stack[-1]
                kids = children_map.get(node, [])
                if idx < len(kids):
                    stack[-1] = (node, idx + 1)
                    child = kids[idx]
                    st = state.get(child, 0)
                    if st == 0:
                        state[child] = 1
                        stack.append((child, 0))
                    # st == 1 (cycle; impossible while part_of is acyclic) -> uncovered below
                    continue
                stack.pop()
                if is_direct(node):
                    covered[node] = True
                elif kids:
                    covered[node] = all(covered.get(k, False) for k in kids)
                else:
                    covered[node] = False
                state[node] = 2
        return covered

    coverage = _compute_coverage(tree_ids, children_map, _is_directly_covered)

    breakdown: list[dict[str, Any]] = []
    leaf_ids: list[str] = []
    covered_leaves: list[str] = []
    uncovered_gaps: list[str] = []
    unimplemented_gaps: list[str] = []
    untested_gaps: list[str] = []
    tombstoned_gaps: list[str] = []

    for req_id in tree_ids:
        node = graph._nodes[req_id]
        sub_reqs = children_map.get(req_id, [])
        direct_impls, tombstoned_impls = impl_split[req_id]
        direct_supports, tombstoned_supports = supp_split[req_id]
        has_impl = len(direct_impls) > 0
        has_tests = len(direct_supports) > 0
        covered = coverage[req_id]

        is_leaf = len(sub_reqs) == 0
        if is_leaf:
            leaf_ids.append(req_id)
            if not has_impl:
                unimplemented_gaps.append(req_id)
            if not has_tests:
                untested_gaps.append(req_id)
            if covered:
                covered_leaves.append(req_id)
            else:
                uncovered_gaps.append(req_id)
                if _would_be_covered_with_tombstones(req_id):
                    tombstoned_gaps.append(req_id)

        breakdown.append(
            {
                "id": req_id,
                "description": _engine_text.md_single_line(node.description, DESC_PREVIEW_CHARS),
                "sub_requirements": sub_reqs,
                "implemented_by": direct_impls,
                "supported_by": direct_supports,
                "has_implementation": has_impl,
                "has_tests": has_tests,
                "is_leaf": is_leaf,
                "covered": covered,
                "tombstoned_implementers": tombstoned_impls,
                "tombstoned_supporters": tombstoned_supports,
            }
        )

    total_leaves = len(leaf_ids)
    coverage_pct = round((len(covered_leaves) / total_leaves) * 100.0, 2) if total_leaves else 0.0

    return {
        "root_requirement": root.id,
        "require_tests": require_tests,
        "total_requirements_in_tree": len(tree_ids),
        "leaf_requirements": leaf_ids,
        "covered_requirements": covered_leaves,
        "uncovered_gaps": uncovered_gaps,
        "unimplemented_gaps": unimplemented_gaps,
        "untested_gaps": untested_gaps,
        "tombstoned_gaps": tombstoned_gaps,
        "coverage_percent": coverage_pct,
        "is_fully_covered": len(uncovered_gaps) == 0 and total_leaves > 0,
        "requirements": breakdown,
    }
