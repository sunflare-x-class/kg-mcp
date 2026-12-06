"""Graph analysis MCP tools for topological sorting, lineage, blast radius, and stats."""

from __future__ import annotations

from typing import Any

from kg_mcp.models import KGError
from kg_mcp.tools import MCPServer, ToolContext, format_error, instrument_tool


def register_analysis_tools(mcp: MCPServer, ctx: ToolContext) -> None:
    """Register structural and dependency analysis tools on the server instance."""

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_topological_sort(relation: str) -> dict[str, Any]:
        """Return deterministic Kahn's topological order for an active acyclic relation."""
        try:
            order = ctx.graph.topological_sort(relation)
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
        """Return all ancestor nodes with a directed path into node_id within relation."""
        try:
            ancestors = ctx.graph.get_ancestors(node_id=node_id, relation=relation)
            return {
                "ok": True,
                "node_id": node_id,
                "relation": relation,
                "ancestors": ancestors,
                "count": len(ancestors),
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
    def kg_analyze_blast_radius(node_id: str) -> dict[str, Any]:
        """Analyze downstream impact if node_id changes across depends_on, calls, and inherits_from."""
        try:
            report = ctx.graph.analyze_blast_radius(node_id)
            return {"ok": True, **report}
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_graph_stats() -> dict[str, Any]:
        """Return node counts by type, edge counts by relation, and orphan node IDs."""
        stats = ctx.graph.graph_stats()
        return {"ok": True, **stats}
