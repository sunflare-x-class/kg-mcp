"""Graph analysis MCP tools for topological sorting, lineage, blast radius, and stats."""

from __future__ import annotations

from typing import Any

from kg_mcp.models import KGError
from kg_mcp.tools import MCPServer, ToolContext, format_error, instrument_tool


def register_analysis_tools(mcp: MCPServer, ctx: ToolContext) -> None:
    """Register structural and dependency analysis tools on the server instance."""

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_topological_sort(
        relation: str,
        subset_nodes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Return deterministic Kahn's topological order for an active acyclic relation.

        When subset_nodes is provided, computes the topological order on the FULL relation layer
        first and filters to subset_nodes, strictly preserving ALL transitive dependencies across
        omitted intermediate nodes (no follow-up kg_get_descendants checks needed).
        """
        try:
            order = ctx.graph.topological_sort(relation, subset_nodes=subset_nodes)
            spec = ctx.graph.registry.get_relation(relation)
            return {
                "ok": True,
                "relation": relation,
                "topological_direction": spec.topological_direction.value,
                "order": order,
                "count": len(order),
            }
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_get_ancestors(node_id: str, relation: str) -> dict[str, Any]:
        """Return all ancestor nodes with a directed path into node_id within relation.

        Includes types_summary ({node_type: count}) across all returned ancestors so you do not
        need per-node kg_get_node calls just to check ancestor node types.
        """
        try:
            ancestors = ctx.graph.get_ancestors(node_id=node_id, relation=relation)
            type_counts: dict[str, int] = {}
            for nid in ancestors:
                tval = ctx.graph.get_node(nid).type.value
                type_counts[tval] = type_counts.get(tval, 0) + 1
            return {
                "ok": True,
                "node_id": node_id,
                "relation": relation,
                "ancestors": ancestors,
                "count": len(ancestors),
                "types_summary": dict(sorted(type_counts.items())),
            }
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_get_descendants(node_id: str, relation: str) -> dict[str, Any]:
        """Return all descendant nodes reachable from node_id within relation."""
        try:
            descendants = ctx.graph.get_descendants(node_id=node_id, relation=relation)
            return {
                "ok": True,
                "node_id": node_id,
                "relation": relation,
                "descendants": descendants,
                "count": len(descendants),
            }
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_analyze_blast_radius(node_id: str, compact: bool = True) -> dict[str, Any]:
        """Analyze complete transitive downstream impact if node_id changes across depends_on, calls, and inherits_from.

        Directly resolves node_id and computes the full transitive closure across all active impact
        relations (no follow-up kg_get_ancestors, kg_search_nodes, or kg_list_schema needed).
        compact=True (default) returns concise affected_by_hop entries with each node's id, type, and relations.
        """
        try:
            report = ctx.graph.analyze_blast_radius(node_id, compact=compact)
            return {"ok": True, **report}
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_graph_stats() -> dict[str, Any]:
        """Return node counts by type, edge counts by relation, and orphan node IDs."""
        stats = ctx.graph.graph_stats()
        return {"ok": True, **stats}

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_find_path(
        source: str,
        target: str,
        relations: list[str] | None = None,
        exclude_relations: list[str] | None = None,
        direction: str = "outgoing",
        max_hops: int = 6,
        max_paths: int = 3,
    ) -> dict[str, Any]:
        """Find deterministic shortest simple path(s) between source and target in a single call.

        Directly resolves and validates source/target node IDs (no need to pre-fetch with
        kg_get_node), respects direction ('outgoing', 'incoming', or 'both'), and returns
        found=False with conclusive diagnostics (visited_count, source_degree, target_degree,
        reverse_reachable, diagnostic). When found=False and exhausted=True, the entire reachable
        subgraph was searched and no path of any length exists (no follow-up kg_get_node needed).
        """
        try:
            result = ctx.graph.find_path(
                source=source,
                target=target,
                relations=relations,
                exclude_relations=exclude_relations,
                direction=direction,  # type: ignore[arg-type]
                max_hops=max_hops,
                max_paths=max_paths,
            )
            return {"ok": True, **result}
        except KGError as exc:
            return format_error(exc)
