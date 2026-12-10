"""Graph analysis MCP tools for topological sorting, lineage, blast radius, and stats."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from kg_mcp.limits import MAX_HOPS, MAX_SUBSET_NODES
from kg_mcp.tools import (
    ForgivingDirectionParam,
    ForgivingExcludeRelationsParam,
    ForgivingRelationParam,
    ForgivingRelationsParam,
    ForgivingSubsetNodesParam,
    MCPServer,
    NodeIdParam,
    PrefixParam,
    ToolContext,
    forgiving_int,
    guarded_tool,
    instrument_tool,
)


#: Optional get_lineage keys appended (in this order) after the v0.3.2 lineage payload.
LINEAGE_EXTRA_KEYS = ("direct", "max_depth", "via_cycle_fallback", "hint")


def register_analysis_tools(mcp: MCPServer, ctx: ToolContext) -> None:
    """Register structural and dependency analysis tools on the server instance."""

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_topological_sort(
        relation: ForgivingRelationParam,
        subset_nodes: ForgivingSubsetNodesParam = None,
    ) -> dict[str, Any]:
        """Return deterministic topological (Kahn) order for an acyclic relation.

        subset_nodes filters an order computed on the FULL layer, so transitive dependencies
        through omitted nodes still hold. Import cycles recorded as related_to
        (reason='cycle_fallback') are reported in cycle_fallback_edges and cycle_groups.
        """
        with ctx.graph.lock:
            order = ctx.graph.topological_sort(relation, subset_nodes=subset_nodes)
            spec = ctx.graph.registry.get_relation(relation)
            cycle_info = ctx.graph.get_cycle_fallback_analysis(
                relation, subset_nodes=subset_nodes
            )
        payload: dict[str, Any] = {
            "ok": True,
            "relation": relation,
            "topological_direction": spec.topological_direction.value,
            "order": order,
            "count": len(order),
        }
        if cycle_info["cycle_fallback_edges"]:
            payload["recorded_cycles_detected"] = True
            payload["cycle_fallback_edges"] = cycle_info["cycle_fallback_edges"]
            payload["cycle_groups"] = cycle_info["cycle_groups"]
        return payload

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_get_ancestors(
        node_id: NodeIdParam, relation: ForgivingRelationParam, include_cycle_fallback: bool = True
    ) -> dict[str, Any]:
        """Return all nodes with a directed path INTO node_id within relation, plus types_summary.

        inherits_from: returns subclasses. depends_on: returns transitive importers.
        Lists ALL hops; 'direct' = depth-1 only, 'max_depth' = deepest hop. Per-node depth:
        kg_analyze_blast_radius. include_cycle_fallback=True also follows import-cycle edges.
        """
        resolved_id, resolved_from = ctx.graph.resolve_read_node_id(node_id)
        lineage = ctx.graph.get_lineage(
            resolved_id, relation, "ancestors", include_cycle_fallback=include_cycle_fallback
        )
        ancestors = lineage["nodes"]
        type_counts: dict[str, int] = {}
        for nid in ancestors:
            tval = ctx.graph.get_node(nid).type.value
            type_counts[tval] = type_counts.get(tval, 0) + 1
        payload: dict[str, Any] = {
            "ok": True,
            "node_id": resolved_id,
            "relation": relation,
            "ancestors": ancestors,
            "count": len(ancestors),
            "types_summary": dict(sorted(type_counts.items())),
        }
        if resolved_from is not None:
            payload["resolved_from"] = resolved_from
        for key in LINEAGE_EXTRA_KEYS:
            if key in lineage:
                payload[key] = lineage[key]
        return payload

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_get_descendants(
        node_id: NodeIdParam, relation: ForgivingRelationParam, include_cycle_fallback: bool = True
    ) -> dict[str, Any]:
        """Return all nodes reachable FROM node_id within relation.

        inherits_from: returns base classes. depends_on: returns transitive imports.
        Lists ALL hops; 'direct' = depth-1 only, 'max_depth' = deepest hop. Per-node depth:
        kg_analyze_blast_radius. include_cycle_fallback=True also follows import-cycle edges.
        """
        resolved_id, resolved_from = ctx.graph.resolve_read_node_id(node_id)
        lineage = ctx.graph.get_lineage(
            resolved_id, relation, "descendants", include_cycle_fallback=include_cycle_fallback
        )
        descendants = lineage["nodes"]
        payload: dict[str, Any] = {
            "ok": True,
            "node_id": resolved_id,
            "relation": relation,
            "descendants": descendants,
            "count": len(descendants),
        }
        if resolved_from is not None:
            payload["resolved_from"] = resolved_from
        for key in LINEAGE_EXTRA_KEYS:
            if key in lineage:
                payload[key] = lineage[key]
        return payload

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_analyze_blast_radius(
        node_id: NodeIdParam,
        compact: bool = True,
        relations: ForgivingRelationsParam = None,
        id_prefix: PrefixParam = None,
        max_hops: Annotated[int, *forgiving_int(field_name="max_hops", ge=1, le=MAX_HOPS)] | None = None,
        include_cycle_fallback: bool = True,
    ) -> dict[str, Any]:
        """Transitive impact of changing node_id: every node that depends_on, calls or inherits_from it.

        relations=[...] overrides those relations. id_prefix keeps only affected nodes under it
        (e.g. 'pkg/' excludes tests/); max_hops caps depth (max_hops_reached). compact=True
        returns affected_by_hop. include_cycle_fallback=True also follows import-cycle edges.
        """
        resolved_id, resolved_from = ctx.graph.resolve_read_node_id(node_id)
        report = ctx.graph.analyze_blast_radius(
            resolved_id,
            compact=compact,
            relations=relations,
            id_prefix=id_prefix,
            max_hops=max_hops,
            include_cycle_fallback=include_cycle_fallback,
        )
        payload: dict[str, Any] = {"ok": True, **report}
        if resolved_from is not None:
            payload["resolved_from"] = resolved_from
        return payload

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_graph_stats() -> dict[str, Any]:
        """Return node counts by type, edge counts by relation, orphan node IDs, and cycle_fallback_edges_by_relation when present."""
        stats = ctx.graph.graph_stats()
        return {"ok": True, **stats}

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_find_path(
        source: NodeIdParam,
        target: NodeIdParam,
        relations: ForgivingRelationsParam = None,
        exclude_relations: ForgivingExcludeRelationsParam = None,
        direction: ForgivingDirectionParam = "outgoing",
        max_hops: Annotated[int, *forgiving_int(field_name="max_hops", ge=0, le=MAX_HOPS)] = 6,
        max_paths: Annotated[
            int, *forgiving_int(field_name="max_paths", ge=1, le=20, clamp_max=False)
        ] = 3,
        include_cycle_fallback: bool = True,
    ) -> dict[str, Any]:
        """Find the shortest simple path(s) from source to target in one call.

        direction: one of 'outgoing' (default), 'incoming', 'both'.
        found=False carries diagnostics; exhausted=True means no path of any length exists.
        include_cycle_fallback=True lets paths use import-cycle edges (marked cycle_fallback).
        """
        resolved_src, src_from = ctx.graph.resolve_read_node_id(source)
        resolved_tgt, tgt_from = ctx.graph.resolve_read_node_id(target)
        result = ctx.graph.find_path(
            source=resolved_src,
            target=resolved_tgt,
            relations=relations,
            exclude_relations=exclude_relations,
            direction=direction,  # type: ignore[arg-type]
            max_hops=max_hops,
            max_paths=max_paths,
            include_cycle_fallback=include_cycle_fallback,
        )
        payload: dict[str, Any] = {"ok": True, **result}
        resolved_parts = [p for p in (src_from, tgt_from) if p is not None]
        if resolved_parts:
            payload["resolved_from"] = ", ".join(resolved_parts)
        return payload
