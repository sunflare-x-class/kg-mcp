"""Graph analysis MCP tools for topological sorting, blast radius, path finding, and stats."""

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


def register_analysis_tools(
    mcp: MCPServer, ctx: ToolContext, *, core_only: bool = False
) -> None:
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
        resolved_subset: list[str] | None = None
        resolved_from_items: list[str] = []
        with ctx.graph.lock:
            if subset_nodes is not None:
                resolved_subset = []
                for raw_id in subset_nodes:
                    res_id, res_from = ctx.graph.resolve_read_node_id(raw_id)
                    resolved_subset.append(res_id)
                    if res_from is not None:
                        resolved_from_items.append(res_from)
            order = ctx.graph.topological_sort(relation, subset_nodes=resolved_subset)
            spec = ctx.graph.registry.get_relation(relation)
            cycle_info = ctx.graph.get_cycle_fallback_analysis(
                relation, subset_nodes=resolved_subset
            )
        payload: dict[str, Any] = {
            "ok": True,
            "relation": relation,
            "topological_direction": spec.topological_direction.value,
            "order": order,
            "count": len(order),
        }
        if resolved_from_items:
            payload["resolved_from"] = ", ".join(resolved_from_items)
        if cycle_info["cycle_fallback_edges"]:
            payload["recorded_cycles_detected"] = True
            payload["cycle_fallback_edges"] = cycle_info["cycle_fallback_edges"]
            payload["cycle_groups"] = cycle_info["cycle_groups"]
        return payload

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_analyze_blast_radius(
        node_id: NodeIdParam,
        compact: bool = True,
        relations: ForgivingRelationsParam = None,
        within: PrefixParam = None,
        max_hops: Annotated[int, *forgiving_int(field_name="max_hops", ge=1, le=MAX_HOPS)] | None = None,
        include_cycle_fallback: bool = True,
    ) -> dict[str, Any]:
        """Transitive impact of changing node_id: every node that depends_on, calls or inherits_from it.

        relations=[...] overrides those relations. within keeps only affected nodes under it
        (e.g. 'pkg/' excludes tests/); max_hops caps depth (max_hops_reached). compact=True
        returns affected_by_hop. include_cycle_fallback=True also follows import-cycle edges.
        """
        resolved_id, resolved_from = ctx.graph.resolve_read_node_id(node_id)
        report = ctx.graph.analyze_blast_radius(
            resolved_id,
            compact=compact,
            relations=relations,
            id_prefix=within,
            max_hops=max_hops,
            include_cycle_fallback=include_cycle_fallback,
        )
        payload: dict[str, Any] = {"ok": True, **report}
        if resolved_from is not None:
            payload["resolved_from"] = resolved_from
        return payload

    if not core_only:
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
