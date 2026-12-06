"""Requirement traceability and compact LLM context export MCP tools."""

from __future__ import annotations

from typing import Any, Literal

from kg_mcp.models import KGError
from kg_mcp.tools import MCPServer, ToolContext, format_error, instrument_tool


def register_context_tools(mcp: MCPServer, ctx: ToolContext) -> None:
    """Register requirement coverage and context-export tools on the server instance."""

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_trace_requirement_coverage(
        requirement_id: str,
        require_tests: bool = False,
    ) -> dict[str, Any]:
        """Trace sub-requirements (part_of) and implementations (implements), flagging uncovered gaps."""
        try:
            coverage = ctx.graph.trace_requirement_coverage(
                requirement_id=requirement_id,
                require_tests=require_tests,
            )
            return {"ok": True, **coverage}
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_export_context(
        seed_node_id: str,
        max_hops: int = 2,
        relations: list[str] | None = None,
        exclude_relations: list[str] | None = None,
        direction: Literal["both", "outgoing", "incoming"] = "both",
        max_nodes: int | None = 25,
        ranking_mode: str = "bfs",
        focus: str = "default",
        target_dampening_alpha: float = 0.75,
    ) -> str:
        """Export a compact, hub-safe k-hop Markdown subgraph around seed_node_id (ranking_mode: 'bfs', 'dampened', 'multipath', 'affinity'; focus: 'default', 'runtime', 'requirements', 'impact')."""
        try:
            return ctx.graph.export_llm_context(
                seed_node_id=seed_node_id,
                max_hops=max_hops,
                relations=relations,
                exclude_relations=exclude_relations,
                direction=direction,
                max_nodes=max_nodes,
                ranking_mode=ranking_mode,  # type: ignore[arg-type]
                focus=focus,  # type: ignore[arg-type]
                target_dampening_alpha=target_dampening_alpha,
            )
        except KGError as exc:
            return f"Error ({type(exc).__name__}): {exc}"
