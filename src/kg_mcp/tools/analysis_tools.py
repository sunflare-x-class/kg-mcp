"""Graph analysis MCP tools for topological sorting, lineage, blast radius, and stats."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from kg_mcp.limits import MAX_HOPS, MAX_SUBSET_NODES
from kg_mcp.tools import (
    MCPServer,
    NodeIdParam,
    PrefixParam,
    RelationListParam,
    ToolContext,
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
        relation: str,
        subset_nodes: Annotated[list[str], Field(max_length=MAX_SUBSET_NODES)] | None = None,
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
        node_id: NodeIdParam, relation: str, include_cycle_fallback: bool = True
    ) -> dict[str, Any]:
        """Return all nodes with a directed path INTO node_id within relation, plus types_summary.

        inherits_from: returns subclasses. depends_on: returns transitive importers.
        Lists ALL hops; 'direct' = depth-1 only, 'max_depth' = deepest hop. Per-node depth:
        kg_analyze_blast_radius. include_cycle_fallback=True also follows import-cycle edges.
        """
        lineage = ctx.graph.get_lineage(
            node_id, relation, "ancestors", include_cycle_fallback=include_cycle_fallback
        )
        ancestors = lineage["nodes"]
        type_counts: dict[str, int] = {}
        for nid in ancestors:
            tval = ctx.graph.get_node(nid).type.value
            type_counts[tval] = type_counts.get(tval, 0) + 1
        payload: dict[str, Any] = {
            "ok": True,
            "node_id": node_id,
            "relation": relation,
            "ancestors": ancestors,
            "count": len(ancestors),
            "types_summary": dict(sorted(type_counts.items())),
        }
        for key in LINEAGE_EXTRA_KEYS:
            if key in lineage:
                payload[key] = lineage[key]
        return payload

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_get_descendants(
        node_id: NodeIdParam, relation: str, include_cycle_fallback: bool = True
    ) -> dict[str, Any]:
        """Return all nodes reachable FROM node_id within relation.

        inherits_from: returns base classes. depends_on: returns transitive imports.
        Lists ALL hops; 'direct' = depth-1 only, 'max_depth' = deepest hop. Per-node depth:
        kg_analyze_blast_radius. include_cycle_fallback=True also follows import-cycle edges.
        """
        lineage = ctx.graph.get_lineage(
            node_id, relation, "descendants", include_cycle_fallback=include_cycle_fallback
        )
        descendants = lineage["nodes"]
        payload: dict[str, Any] = {
            "ok": True,
            "node_id": node_id,
            "relation": relation,
            "descendants": descendants,
            "count": len(descendants),
        }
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
        relations: RelationListParam = None,
        id_prefix: PrefixParam = None,
        max_hops: Annotated[int, Field(ge=1, le=MAX_HOPS)] | None = None,
        include_cycle_fallback: bool = True,
    ) -> dict[str, Any]:
        """Transitive impact of changing node_id: every node that depends_on, calls or inherits_from it.

        relations=[...] overrides those relations. id_prefix keeps only affected nodes under it
        (e.g. 'pkg/' excludes tests/); max_hops caps depth (max_hops_reached). compact=True
        returns affected_by_hop. include_cycle_fallback=True also follows import-cycle edges.
        """
        report = ctx.graph.analyze_blast_radius(
            node_id,
            compact=compact,
            relations=relations,
            id_prefix=id_prefix,
            max_hops=max_hops,
            include_cycle_fallback=include_cycle_fallback,
        )
        return {"ok": True, **report}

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
        relations: RelationListParam = None,
        exclude_relations: RelationListParam = None,
        direction: str = "outgoing",
        max_hops: Annotated[int, Field(ge=0, le=MAX_HOPS)] = 6,
        max_paths: Annotated[int, Field(ge=1, le=20)] = 3,
        include_cycle_fallback: bool = True,
    ) -> dict[str, Any]:
        """Find the shortest simple path(s) from source to target in one call.

        direction: one of 'outgoing' (default), 'incoming', 'both'.
        found=False carries diagnostics; exhausted=True means no path of any length exists.
        include_cycle_fallback=True lets paths use import-cycle edges (marked cycle_fallback).
        """
        result = ctx.graph.find_path(
            source=source,
            target=target,
            relations=relations,
            exclude_relations=exclude_relations,
            direction=direction,  # type: ignore[arg-type]
            max_hops=max_hops,
            max_paths=max_paths,
            include_cycle_fallback=include_cycle_fallback,
        )
        return {"ok": True, **result}
