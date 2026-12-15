"""Ranking and package-map MCP tools (``kg_rank``, ``kg_packages``)."""

from __future__ import annotations

from typing import Annotated, Any

from kg_mcp.tools import (
    ForgivingRankByParam,
    MCPServer,
    PrefixParam,
    ToolContext,
    forgiving_int,
    guarded_tool,
    instrument_tool,
    resolve_within,
)


def register_rank_tools(mcp: MCPServer, ctx: ToolContext) -> None:
    """Register ``kg_rank`` and ``kg_packages`` on the server instance."""

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_rank(
        by: ForgivingRankByParam,
        within: PrefixParam = None,
        at_least: Annotated[int, *forgiving_int(field_name="at_least", ge=0)] | None = None,
        top: Annotated[int, *forgiving_int(field_name="top", ge=1, le=200)] = 10,
        offset: Annotated[int, *forgiving_int(field_name="offset", ge=0)] = 0,
    ) -> dict[str, Any]:
        """Which files or classes have the most (or >= N) direct links? Ex: kg_rank(by='bases', at_least=2, within='pkg/').

        by: one of 'importers', 'imports', 'subclasses', 'bases'. Counts direct links including cycle-fallback edges.
        """
        result = ctx.graph.rank_nodes(
            by=by, within=resolve_within(ctx, within), at_least=at_least, top=top, offset=offset
        )
        return {"ok": True, **result}

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_packages(
        within: PrefixParam = None,
        depth: Annotated[int, *forgiving_int(field_name="depth", ge=1, le=4)] = 1,
    ) -> dict[str, Any]:
        """How do packages (directories) import each other? Ex: kg_packages(within='pkg/', depth=2).

        Per package: files, classes, internal/in/out import counts; edges from -> to. depth counts below within.
        """
        result = ctx.graph.summarize_packages(within=resolve_within(ctx, within), depth=depth)
        return {"ok": True, **result}


__all__ = ["register_rank_tools"]
