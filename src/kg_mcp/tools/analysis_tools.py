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


def register_analysis_tools(mcp: MCPServer, ctx: ToolContext) -> None:
    """Register structural and dependency analysis tools on the server instance."""

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_topological_sort(
        relation: str,
        subset_nodes: Annotated[list[str], Field(max_length=MAX_SUBSET_NODES)] | None = None,
    ) -> dict[str, Any]:
        """Return deterministic Kahn's topological order for an active acyclic relation.

        When subset_nodes is provided, computes the topological order on the FULL relation layer
        first and filters to subset_nodes, strictly preserving ALL transitive dependencies across
        omitted intermediate nodes (no follow-up kg_get_descendants checks needed). If AST sync
        recorded circular dependencies as related_to (reason='cycle_fallback') edges for
        relation, recorded_cycles_detected=True, cycle_fallback_edges, and cycle_groups are
        automatically included in the response (no separate scan of related_to needed).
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
        """Return all ancestor nodes with a directed path into node_id within relation.

        Includes types_summary ({node_type: count}) across all returned ancestors so you do not
        need per-node kg_get_node calls just to check ancestor node types.
        include_cycle_fallback=True (default) also follows import-cycle edges stored as
        related_to(reason='cycle_fallback'); nodes reached only that way are in via_cycle_fallback.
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
        for key in ("via_cycle_fallback", "hint"):
            if key in lineage:
                payload[key] = lineage[key]
        return payload

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_get_descendants(
        node_id: NodeIdParam, relation: str, include_cycle_fallback: bool = True
    ) -> dict[str, Any]:
        """Return all descendant nodes reachable from node_id within relation.

        include_cycle_fallback=True (default) also follows import-cycle edges stored as
        related_to(reason='cycle_fallback'); nodes reached only that way are in via_cycle_fallback.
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
        for key in ("via_cycle_fallback", "hint"):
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
        """Analyze transitive downstream impact if node_id changes across depends_on, calls, and inherits_from.

        Directly resolves node_id and computes the transitive closure across active impact
        relations (or the explicit relations subset; no follow-up kg_get_ancestors, kg_search_nodes,
        or kg_list_schema needed). Pass id_prefix to scope affected callers (e.g. 'pkg/' to
        exclude tests/) and max_hops (1-32) to cap traversal depth (returns max_hops_reached).
        compact=True (default) returns concise affected_by_hop entries with each node's id, type, and relations.
        include_cycle_fallback=True (default) also follows cycle_fallback edges.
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
        """Find deterministic shortest simple path(s) between source and target in a single call.

        direction: one of 'outgoing' (default), 'incoming', 'both'.
        Directly resolves and validates source/target node IDs (no need to pre-fetch with
        kg_get_node), respects direction, and returns
        found=False with conclusive diagnostics (visited_count, source_degree, target_degree,
        reverse_reachable, diagnostic). When found=False and exhausted=True, the entire reachable
        subgraph was searched and no path of any length exists (no follow-up kg_get_node needed).
        include_cycle_fallback=True (default) lets paths use cycle_fallback edges (marked
        cycle_fallback=true).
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
