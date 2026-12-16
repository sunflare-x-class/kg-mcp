"""Ranked, size-capped Markdown export of the subgraph around a seed node, for LLM context (read-only)."""

from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING, Literal

from kg_mcp import _engine_text
from kg_mcp.limits import EXPORT_DESC_CHARS
from kg_mcp.models import GraphValidationError, RelationNotFoundError, ResponseTooLargeError

if TYPE_CHECKING:
    from kg_mcp.engine import LayeredKnowledgeGraph


def export_llm_context(
    graph: LayeredKnowledgeGraph,
    seed_node_id: str,
    max_hops: int = 2,
    relations: list[str] | None = None,
    exclude_relations: list[str] | None = None,
    direction: Literal["both", "outgoing", "incoming"] = "both",
    max_nodes: int | None = 25,
    ranking_mode: Literal["bfs", "dampened", "multipath", "affinity"] = "bfs",
    focus: Literal["default", "runtime", "requirements", "impact"] = "default",
    target_dampening_alpha: float = 0.75,
    cycle_fallback_weight: float | None = None,
    max_chars: int | None = None,
    resolved_from: str | None = None,
) -> str:
    """Extract a compact, hub-safe k-hop Markdown subgraph around seed_node_id.

    IDs are rendered as escaped code spans and descriptions are collapsed to one line
    (at most EXPORT_DESC_CHARS), so node text cannot forge Markdown structure. With
    ``max_chars`` set (>= 1000), the result, footer included, never exceeds it: triples
    are dropped from the end first, then node lines (the seed is always kept).
    """
    seed_id = graph.get_node(seed_node_id).id
    if max_chars is not None and (
        isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1000
    ):
        raise GraphValidationError("max_chars must be an integer >= 1000 when specified.")
    if max_hops < 0:
        raise GraphValidationError("max_hops must be >= 0.")
    if direction not in ("both", "outgoing", "incoming"):
        raise GraphValidationError(
            f"Invalid direction '{direction}'. Must be one of: both, outgoing, incoming."
        )
    if max_nodes is not None and max_nodes < 1:
        raise GraphValidationError("max_nodes must be >= 1 when specified.")
    if ranking_mode not in ("bfs", "dampened", "multipath", "affinity"):
        raise GraphValidationError(
            f"Invalid ranking_mode '{ranking_mode}'. "
            "Must be one of: bfs, dampened, multipath, affinity."
        )
    if focus not in graph.FOCUS_RELATION_WEIGHTS:
        valid_focus = ", ".join(graph.FOCUS_RELATION_WEIGHTS)
        raise GraphValidationError(
            f"Invalid focus '{focus}'. Must be one of: {valid_focus}."
        )
    if (
        isinstance(target_dampening_alpha, bool)
        or not math.isfinite(target_dampening_alpha)
        or target_dampening_alpha < 0.0
    ):
        raise GraphValidationError("target_dampening_alpha must be a finite number >= 0.0.")
    if cycle_fallback_weight is not None and (
        isinstance(cycle_fallback_weight, bool)
        or not math.isfinite(cycle_fallback_weight)
        or cycle_fallback_weight < 0.0
    ):
        raise GraphValidationError(
            "cycle_fallback_weight must be a finite number >= 0.0 when specified."
        )

    if relations is None:
        selected_relations = [spec.name for spec in graph.registry.active_relations()]
    else:
        selected_relations = [graph.registry.get_relation(rel).name for rel in relations]

    if exclude_relations:
        for rel in exclude_relations:
            if not graph.registry.is_known_relation(rel):
                active = ", ".join(spec.name for spec in graph.registry.active_relations())
                raise RelationNotFoundError(
                    f"Unknown relation '{rel}' in exclude_relations. Active relations: [{active}]."
                )
        excluded_set = set(exclude_relations)
        selected_relations = [rel for rel in selected_relations if rel not in excluded_set]

    selected_relations = list(dict.fromkeys(selected_relations))
    use_out = direction in ("both", "outgoing")
    use_in = direction in ("both", "incoming")
    weights = graph.FOCUS_RELATION_WEIGHTS[focus]
    rel_entries: list[tuple[str, float, dict[str, set[str]], dict[str, set[str]]]] = [
        (
            rel,
            weights.get(rel, 0.5),
            graph._outgoing.get(rel, {}),
            graph._incoming.get(rel, {}),
        )
        for rel in selected_relations
    ]

    all_distances: dict[str, int] = {seed_id: 0}
    all_ranked: list[str] = [seed_id]
    use_plain_bfs = ranking_mode == "bfs" and focus == "default"

    if use_plain_bfs:
        queue: deque[str] = deque([seed_id])
        while queue:
            current = queue.popleft()
            hop = all_distances[current]
            if hop >= max_hops:
                continue

            neighbors: set[str] = set()
            for _rel, _w, out_m, in_m in rel_entries:
                if use_out and out_m:
                    neighbors.update(out_m.get(current, ()))
                if use_in and in_m:
                    neighbors.update(in_m.get(current, ()))
            for nxt in sorted(neighbors):
                if nxt not in all_distances:
                    all_distances[nxt] = hop + 1
                    all_ranked.append(nxt)
                    queue.append(nxt)
    else:
        degree_cache: dict[str, int] = {}

        def get_degree(nid: str) -> int:
            cached = degree_cache.get(nid)
            if cached is not None:
                return cached
            deg = 0
            for _rel, _w, out_m, in_m in rel_entries:
                if out_m:
                    deg += len(out_m.get(nid, ()))
                if in_m:
                    deg += len(in_m.get(nid, ()))
            degree_cache[nid] = deg
            return deg

        hop1_nodes: list[str] = []
        hop1_weights: dict[str, float] = {}
        if max_hops >= 1:
            hop1_weights = collect_weighted_neighbors(
                graph,
                seed_id,
                rel_entries,
                use_out,
                use_in,
                all_distances,
                cycle_fallback_weight,
            )
            hop1_candidates = sorted(
                hop1_weights,
                key=lambda nid: (-round(hop1_weights[nid], 12), nid),
            )
            for nxt in hop1_candidates:
                all_distances[nxt] = 1
                all_ranked.append(nxt)
                hop1_nodes.append(nxt)

        hop2_nodes: list[str] = []
        if max_hops >= 2 and hop1_nodes:
            hop2_raw: dict[str, float] = {}
            use_max = ranking_mode == "dampened"
            for u in hop1_nodes:
                d_u = get_degree(u)
                denom = math.log2(d_u + 2)
                w1 = hop1_weights[u]
                best_w2 = collect_weighted_neighbors(
                    graph,
                    u,
                    rel_entries,
                    use_out,
                    use_in,
                    all_distances,
                    cycle_fallback_weight,
                )
                for v, w2 in best_w2.items():
                    contrib = (w1 * w2) / denom
                    if use_max:
                        prev = hop2_raw.get(v)
                        if prev is None or contrib > prev:
                            hop2_raw[v] = contrib
                    else:
                        hop2_raw[v] = hop2_raw.get(v, 0.0) + contrib

            if ranking_mode == "affinity":
                alpha = target_dampening_alpha
                hop2_scores = {}
                for v, raw in hop2_raw.items():
                    try:
                        denom = (get_degree(v) + 1) ** alpha
                    except OverflowError:
                        denom = math.inf
                    hop2_scores[v] = 0.0 if math.isinf(denom) else raw / denom
            else:
                hop2_scores = hop2_raw

            hop2_candidates = sorted(
                hop2_scores,
                key=lambda nid: (-round(hop2_scores[nid], 12), nid),
            )
            for nxt in hop2_candidates:
                all_distances[nxt] = 2
                all_ranked.append(nxt)
                hop2_nodes.append(nxt)

        frontier = hop2_nodes
        for hop in range(3, max_hops + 1):
            if not frontier:
                break
            next_set: set[str] = set()
            for u in frontier:
                for _rel, _w, out_m, in_m in rel_entries:
                    if use_out and out_m:
                        next_set.update(out_m.get(u, ()))
                    if use_in and in_m:
                        next_set.update(in_m.get(u, ()))
            next_candidates = sorted(nxt for nxt in next_set if nxt not in all_distances)
            next_frontier: list[str] = []
            for nxt in next_candidates:
                all_distances[nxt] = hop
                all_ranked.append(nxt)
                next_frontier.append(nxt)
            frontier = next_frontier

    if max_nodes is not None and len(all_ranked) > max_nodes:
        truncated = True
        selected = all_ranked[:max_nodes]
        omitted_nodes = all_ranked[max_nodes:]
    else:
        truncated = False
        selected = all_ranked
        omitted_nodes = []

    visited_set = set(selected)
    if use_plain_bfs:
        ordered_nodes = sorted(visited_set, key=lambda nid: (all_distances[nid], nid))
    else:
        ordered_nodes = selected

    sorted_visited = sorted(visited_set)
    triples: list[tuple[str, str, str]] = []
    for rel in sorted(selected_relations):
        out_m = graph._outgoing.get(rel)
        if not out_m:
            continue
        for src in sorted_visited:
            targets = out_m.get(src)
            if not targets:
                continue
            for tgt in sorted(targets & visited_set):
                triples.append((src, rel, tgt))

    relations_line = (
        f"Relations: {', '.join(selected_relations) if selected_relations else 'none'} "
        f"| Direction: {direction}"
    )
    if not use_plain_bfs:
        effective = ranking_mode if ranking_mode != "bfs" else f"weighted-sum(focus={focus})"
        relations_line += f" | Ranking: {effective}"
    header_lines = [
        f"# Context Subgraph (ranked and truncated, not exhaustive): {_engine_text.escape_controls(seed_id)} (max_hops={max_hops})",
        relations_line,
    ]
    if resolved_from is not None:
        header_lines.append(f"Resolved from: {_engine_text.md_code_span(resolved_from)}")
    header_lines.append("")

    node_lines: list[str] = []
    for nid in ordered_nodes:
        node = graph._nodes[nid]
        d = _engine_text.md_single_line(node.description, EXPORT_DESC_CHARS)
        desc = f": {d}" if d else ""
        node_lines.append(
            f"- {_engine_text.md_code_span(node.id)} [{node.type.value}, hop={all_distances[nid]}]{desc}"
        )
    escaped_ids = {nid: _engine_text.escape_controls(nid) for nid in visited_set}
    triple_lines = [
        f"- {escaped_ids[src]} --[{rel}]--> {escaped_ids[tgt]}" for src, rel, tgt in triples
    ]
    max_nodes_footer: str | None = None
    if truncated:
        top_omitted = ", ".join(_engine_text.escape_controls(nid) for nid in omitted_nodes[:5])
        max_nodes_footer = (
            f"Truncated at max_nodes={max_nodes} "
            f"({len(omitted_nodes)} nodes omitted; top omitted: {top_omitted})"
        )

    def _render(kept_n: int, kept_t: int, char_footer: str | None) -> str:
        lines = [*header_lines, f"## Nodes ({kept_n})", *node_lines[:kept_n]]
        lines.append("")
        lines.append(f"## Triples ({kept_t})")
        if kept_t:
            lines.extend(triple_lines[:kept_t])
        else:
            lines.append("- (none)")
        if max_nodes_footer is not None:
            lines.append("")
            lines.append(max_nodes_footer)
        if char_footer is not None:
            lines.append("")
            lines.append(char_footer)
        return "\n".join(lines)

    total_n = len(node_lines)
    total_t = len(triple_lines)
    full = _render(total_n, total_t, None)
    if max_chars is None or len(full) <= max_chars:
        return full

    node_prefix = [0]
    for line in node_lines:
        node_prefix.append(node_prefix[-1] + len(line))
    triple_prefix = [0]
    for line in triple_lines:
        triple_prefix.append(triple_prefix[-1] + len(line))
    fixed_chars = sum(len(line) for line in header_lines)
    if max_nodes_footer is not None:
        fixed_chars += len(max_nodes_footer)
    fixed_line_count = len(header_lines) + 2 + 2 + (2 if max_nodes_footer is not None else 0)

    def _char_footer(kept_n: int, kept_t: int) -> str:
        return (
            f"Output truncated at max_chars={max_chars} "
            f"({total_t - kept_t} triples, {total_n - kept_n} nodes omitted)"
        )

    def _rendered_len(kept_n: int, kept_t: int) -> int:
        chars = (
            fixed_chars
            + len(f"## Nodes ({kept_n})")
            + len(f"## Triples ({kept_t})")
            + node_prefix[kept_n]
            + (triple_prefix[kept_t] if kept_t else len("- (none)"))
            + len(_char_footer(kept_n, kept_t))
        )
        line_count = fixed_line_count + kept_n + (kept_t if kept_t else 1) + 1
        return chars + line_count - 1

    kept_n, kept_t = total_n, total_t
    while kept_t > 0 and _rendered_len(kept_n, kept_t) > max_chars:
        kept_t -= 1
    while kept_n > 1 and _rendered_len(kept_n, kept_t) > max_chars:
        kept_n -= 1
    if _rendered_len(kept_n, kept_t) > max_chars:
        raise ResponseTooLargeError(
            f"Export cannot fit max_chars={max_chars}: the seed-only rendering needs "
            f"{_rendered_len(kept_n, kept_t)} chars. Restrict relations or raise the budget."
        )
    result = _render(kept_n, kept_t, _char_footer(kept_n, kept_t))
    assert len(result) <= max_chars
    return result


def collect_weighted_neighbors(
    graph: LayeredKnowledgeGraph,
    node_id: str,
    rel_entries: list[tuple[str, float, dict[str, set[str]], dict[str, set[str]]]],
    use_out: bool,
    use_in: bool,
    excluded: dict[str, int],
    cycle_fallback_weight: float | None,
) -> dict[str, float]:
    """Collect unvisited direct neighbors mapped to their highest active relation weight."""
    best_weights: dict[str, float] = {}
    for rel, w_rel, out_m, in_m in rel_entries:
        check_cf = cycle_fallback_weight is not None and rel == "related_to"
        if use_out and out_m:
            for nxt in out_m.get(node_id, ()):
                if nxt in excluded:
                    continue
                w = w_rel
                if check_cf:
                    edge_obj = graph._edges.get((node_id, nxt, rel))
                    if (
                        edge_obj is not None
                        and edge_obj.metadata.get("reason") == "cycle_fallback"
                    ):
                        w = cycle_fallback_weight  # type: ignore[assignment]
                prev = best_weights.get(nxt)
                if prev is None or w > prev:
                    best_weights[nxt] = w
        if use_in and in_m:
            for nxt in in_m.get(node_id, ()):
                if nxt in excluded:
                    continue
                w = w_rel
                if check_cf:
                    edge_obj = graph._edges.get((nxt, node_id, rel))
                    if (
                        edge_obj is not None
                        and edge_obj.metadata.get("reason") == "cycle_fallback"
                    ):
                        w = cycle_fallback_weight  # type: ignore[assignment]
                prev = best_weights.get(nxt)
                if prev is None or w > prev:
                    best_weights[nxt] = w
    return best_weights
